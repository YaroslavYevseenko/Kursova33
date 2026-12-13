"""OntologyValidator — перевірка онтології перед збереженням та експортом.

Три рівні перевірок (версія 2.0):
  * structural — цілісність моделі (імена, посилання, цикли ієрархії, дублікати). Порушення є ПОМИЛКАМИ:
    онтологію з ними не можна зберегти чи експортувати;
  * logical — узгодженість із TBox базового словника: domain/range властивостей, неперетинні класи (owl:disjointWith),
    взаємовиключні напрями (A locatedIn B і B locatedIn A), цикли транзитивних властивостей. Це ПОПЕРЕДЖЕННЯ:
    користувач може свідомо створити такі твердження, але має про них знати;
  * factual — простежуваність тверджень: автоматичні відношення без речення-доказу чи джерела, низька впевненість,
    індивіди без джерела. Також попередження.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.models.ontology import Ontology
from app.models.vocabulary import CLASS_CATALOG, RELATION_CATALOG, disjoint

NCNAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")
PREDICATE_RE = re.compile(r"^[a-z][A-Za-z0-9_]*$")

LOW_CONFIDENCE = 0.5


@dataclass
class Issue:
    level: str  # structural | logical | factual
    severity: str  # error | warning
    message: str
    ref: str | None = None  # id індивіда/відношення/класу

    def as_dict(self) -> dict:
        return {"level": self.level, "severity": self.severity, "message": self.message, "ref": self.ref}


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    def add(self, level: str, severity: str, message: str, ref: str | None = None) -> None:
        self.issues.append(Issue(level, severity, message, ref))

    @property
    def errors(self) -> list[str]:
        return [i.message for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[str]:
        return [i.message for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> dict:
        out: dict[str, int] = {}
        for i in self.issues:
            out[i.level] = out.get(i.level, 0) + 1
        return out

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings,
                "issues": [i.as_dict() for i in self.issues], "summary": self.summary()}


class OntologyValidator:
    def validate(self, ont: Ontology) -> ValidationReport:
        rep = ValidationReport()
        self._structural(ont, rep)
        if rep.ok:  # логічні та фактичні перевірки мають сенс лише для структурно цілісної моделі
            self._logical(ont, rep)
            self._factual(ont, rep)
        return rep

    # ------------------------------------------------------------------ структурні
    @staticmethod
    def _structural(ont: Ontology, rep: ValidationReport) -> None:
        err = lambda msg, ref=None: rep.add("structural", "error", msg, ref)  # noqa: E731
        if not ont.name.strip():
            err("Онтологія не має назви")

        names: dict[str, str] = {}
        for c in ont.classes.values():
            if not NCNAME_RE.match(c.name):
                err(f"Некоректне ім'я класу '{c.name}'", c.id)
            if c.name in names:
                err(f"Дубльоване ім'я '{c.name}'", c.id)
            names[c.name] = c.id
            if c.parent_id and c.parent_id not in ont.classes:
                err(f"Клас '{c.name}' посилається на неіснуючий батьківський клас", c.id)
        for c in ont.classes.values():
            seen, cur = set(), c.parent_id
            while cur and cur in ont.classes:
                if cur in seen or cur == c.id:
                    err(f"Цикл в ієрархії класів біля '{c.name}'", c.id)
                    break
                seen.add(cur)
                cur = ont.classes[cur].parent_id

        for ind in ont.individuals.values():
            if not NCNAME_RE.match(ind.local_name):
                err(f"Некоректне локальне ім'я індивіда '{ind.local_name}'", ind.id)
            if ind.local_name in names:
                err(f"Дубльоване ім'я '{ind.local_name}'", ind.id)
            names[ind.local_name] = ind.id
            if not ind.label.strip():
                err(f"Індивід '{ind.local_name}' не має назви", ind.id)
            for cid in ind.class_ids:
                if cid not in ont.classes:
                    err(f"Індивід '{ind.label}' належить до неіснуючого класу", ind.id)
            for sid in ind.source_ids:
                if sid not in ont.sources:
                    err(f"Індивід '{ind.label}' посилається на неіснуюче джерело", ind.id)
            if not ind.class_ids:
                rep.add("structural", "warning", f"Індивід '{ind.label}' не віднесено до жодного класу", ind.id)

        seen_triples = set()
        for r in ont.relations.values():
            if r.subject_id not in ont.individuals or r.object_id not in ont.individuals:
                err(f"Відношення '{r.predicate}' посилається на неіснуючий індивід", r.id)
                continue
            if r.subject_id == r.object_id:
                err(f"Відношення '{r.predicate}' індивіда до самого себе", r.id)
            if not PREDICATE_RE.match(r.predicate):
                err(f"Некоректне ім'я властивості '{r.predicate}'", r.id)
            if r.kind not in ("semantic", "associative"):
                err(f"Некоректний вид відношення '{r.kind}'", r.id)
            if r.key() in seen_triples:
                err(f"Дубльоване відношення '{r.predicate}'", r.id)
            seen_triples.add(r.key())
            if r.source_id and r.source_id not in ont.sources:
                err(f"Відношення '{r.predicate}' посилається на неіснуюче джерело", r.id)
            if r.confidence is not None and not 0 <= r.confidence <= 1:
                err(f"Впевненість відношення '{r.predicate}' поза межами [0, 1]", r.id)

    # ------------------------------------------------------------------ логічні (TBox)
    @staticmethod
    def _catalog_classes(ont: Ontology, ind) -> set[str]:
        """Імена класів каталогу, до яких належить індивід (з урахуванням ієрархії онтології)."""
        out: set[str] = set()
        for cid in ind.class_ids:
            cur, guard = ont.classes.get(cid), 0
            while cur is not None and guard < 50:
                out.add(cur.name)
                cur = ont.classes.get(cur.parent_id) if cur.parent_id else None
                guard += 1
        return out

    def _logical(self, ont: Ontology, rep: ValidationReport) -> None:
        warn = lambda msg, ref=None: rep.add("logical", "warning", msg, ref)  # noqa: E731
        cls_of = {i.id: self._catalog_classes(ont, i) for i in ont.individuals.values()}

        for ind in ont.individuals.values():
            known = sorted(c for c in cls_of[ind.id] if c in CLASS_CATALOG)
            for i, a in enumerate(known):
                for b in known[i + 1:]:
                    if disjoint(a, b):
                        warn(f"Індивід '{ind.label}' належить до неперетинних класів {a} і {b}", ind.id)

        pairs: dict[tuple[str, str, str], str] = {}
        edges: dict[str, dict[str, set[str]]] = {}
        for r in ont.relations.values():
            spec = RELATION_CATALOG.get(r.predicate)
            s, o = ont.individuals[r.subject_id], ont.individuals[r.object_id]
            if spec is None:
                continue
            if spec.kind != r.kind:
                warn(f"Відношення '{r.predicate}' позначене як {r.kind}, а в словнику — {spec.kind}", r.id)
            for side, ind, allowed in (("domain", s, spec.domain), ("range", o, spec.range)):
                have = {c for c in cls_of[ind.id] if c in CLASS_CATALOG}
                if allowed and have and not (have & set(allowed)):
                    warn(f"'{s.label} {r.predicate} {o.label}': клас {', '.join(sorted(have))} індивіда "
                         f"'{ind.label}' не входить до {side} ({', '.join(allowed)})", r.id)
            if not spec.symmetric and r.kind == "semantic":
                rev = (r.object_id, r.predicate, r.subject_id)
                if rev in pairs:
                    warn(f"Взаємовиключні твердження: '{s.label} {r.predicate} {o.label}' і зворотне", r.id)
                pairs[r.key()] = r.id
            if spec.transitive:
                edges.setdefault(r.predicate, {}).setdefault(r.subject_id, set()).add(r.object_id)

        for pred, graph in edges.items():
            for cycle in _cycles(graph):
                if len(cycle) > 3:  # цикли з двох вершин ([a, b, a]) вже повідомлені як взаємовиключні
                    labels = " → ".join(ont.individuals[x].label for x in cycle)
                    warn(f"Цикл транзитивної властивості {pred}: {labels}")

    # ------------------------------------------------------------------ фактичні (простежуваність)
    @staticmethod
    def _factual(ont: Ontology, rep: ValidationReport) -> None:
        warn = lambda msg, ref=None: rep.add("factual", "warning", msg, ref)  # noqa: E731
        for r in ont.relations.values():
            if r.origin != "auto" or r.kind != "semantic":
                continue
            s, o = ont.individuals[r.subject_id].label, ont.individuals[r.object_id].label
            if not r.evidence.strip():
                warn(f"Відношення '{s} {r.predicate} {o}' не має речення-доказу", r.id)
            if not r.source_id:
                warn(f"Відношення '{s} {r.predicate} {o}' не має джерела", r.id)
            if r.confidence is not None and r.confidence < LOW_CONFIDENCE:
                warn(f"Низька впевненість ({r.confidence:.2f}) відношення '{s} {r.predicate} {o}'", r.id)
        for ind in ont.individuals.values():
            if ind.origin == "auto" and not ind.source_ids:
                warn(f"Індивід '{ind.label}' не пов'язаний із жодним джерелом", ind.id)


def _cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Прості цикли орієнтованого графа (по одному на сильно зв'язну компоненту, достатньо для діагностики)."""
    out, state, stack = [], {}, []

    def dfs(v: str) -> None:
        state[v] = 1
        stack.append(v)
        for w in graph.get(v, ()):
            if state.get(w) == 1:
                out.append(stack[stack.index(w):] + [w])
            elif w not in state:
                dfs(w)
        stack.pop()
        state[v] = 2

    for v in list(graph):
        if v not in state:
            dfs(v)
    return out
