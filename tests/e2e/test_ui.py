"""Наскрізні браузерні тести вебінтерфейсу (Playwright + Chromium)."""
import time

import httpx
import pytest
from rdflib import Graph
from rdflib.namespace import OWL, RDF

pytestmark = pytest.mark.e2e


def test_home_page_loads_and_shows_provider_status(page, server):
    page.goto(server + "/")
    assert page.title().startswith("OntoBuilder")
    page.wait_for_selector("#provider-status.warn")
    assert "не налаштовано" in page.inner_text("#provider-status")
    assert not page.errors


def test_empty_query_rejected_in_ui(page, server):
    page.goto(server + "/#/new")
    page.click("#btn-search")
    assert "Введіть ключове слово" in page.inner_text("#q-error")
    page.fill("#q", "   ")
    page.click("#btn-auto")
    assert "Введіть ключове слово" in page.inner_text("#q-error")
    assert page.is_hidden("#job-card")


def test_missing_api_key_message(page, server):
    page.goto(server + "/#/new")
    page.fill("#q", "ontology")
    page.select_option("#provider", "serper")
    page.click("#btn-search")
    page.wait_for_selector(".toast.err")
    assert ".env" in page.inner_text(".toast.err")


def test_full_scenario_search_select_build_edit_export(page, server, tmp_path):
    page.goto(server + "/#/new")
    page.fill("#q", "technology companies")
    page.select_option("#provider", "demo")
    assert page.is_visible("#test-mode-note")
    page.select_option("#num", "10")
    page.click("#btn-search")
    page.wait_for_selector("#results li.result")
    titles = page.locator("#results .r-title").all_inner_texts()
    assert titles and all("[ТЕСТ]" in t for t in titles)
    # зняти вибір з останнього джерела
    boxes = page.locator("#results input[type=checkbox]")
    n = boxes.count()
    boxes.nth(n - 1).uncheck()
    assert page.inner_text("#sel-count") == str(n - 1)
    page.click("#btn-analyze-selected")
    page.wait_for_selector("#job-result button.primary", timeout=120_000)
    assert "Онтологію сформовано" in page.inner_text("#job-stage")
    assert page.locator("#job-stages li.done").count() == 8
    assert "ТЕСТОВОГО" in page.inner_text("#job-result")
    page.click("#job-result button.primary")
    page.wait_for_selector("#view-editor:not([hidden])")
    page.wait_for_function("window.ontoGraph && window.ontoGraph.cy.nodes('.ind').length > 0")
    oid = page.url.rsplit("/", 1)[-1]
    api = httpx.get(f"{server}/api/ontologies/{oid}").json()
    # граф і списки відповідають даним
    assert page.evaluate("window.ontoGraph.cy.nodes('.ind').length") == len(api["individuals"])
    assert page.evaluate("window.ontoGraph.cy.edges('.rel').length") == len(api["relations"])
    assert page.inner_text("#cnt-ind") == str(len(api["individuals"]))
    assert page.is_visible("#ed-test-badge")
    # пошук індивіда на графі
    page.fill("#graph-search", "Microsoft")
    page.wait_for_function("window.ontoGraph.cy.nodes('.match').length >= 1")
    # фільтр за класом ховає вершини
    org_label = page.locator("#class-filter label", has_text="Організація")
    org_label.locator("input").uncheck()
    hidden = page.evaluate("window.ontoGraph.cy.nodes('.ind').filter(n => n.style('display') === 'none').length")
    assert hidden > 0
    org_label.locator("input").check()
    # вибір індивіда в списку → панель властивостей
    page.fill("#side-filter", "Microsoft")
    page.click("#side-list li >> text=Microsoft")
    page.wait_for_selector("#props h3")
    assert page.inner_text("#props h3") == "Microsoft"
    assert "евристична" in page.inner_text("#props")
    # додати клас
    page.click(".tab[data-tab=classes]")
    page.click("#btn-add")
    page.fill("#modal-body input[name=label]", "Дослідницька лабораторія")
    page.click("#modal-actions .btn.primary")
    page.wait_for_selector(".toast.ok")
    # додати індивід з цим класом
    page.click(".tab[data-tab=individuals]")
    page.click("#btn-add")
    page.fill("#modal-body input[name=label]", "Тестова Лабораторія")
    page.locator("#modal-body .checks label", has_text="Дослідницька лабораторія").locator("input").check()
    page.click("#modal-actions .btn.primary")
    page.wait_for_function("document.querySelector('#props h3')?.textContent === 'Тестова Лабораторія'")
    # додати відношення від нового індивіда до Microsoft
    page.click("#props button:has-text('+ Відношення')")
    ms_id = next(i["id"] for i in api["individuals"] if i["label"] == "Microsoft")
    page.select_option("#modal-body select[name=object_id]", ms_id)
    page.fill("#modal-body input[name=predicate]", "partOf")
    page.click("#modal-actions .btn.primary")
    page.wait_for_selector("#props h3:text('partOf')")
    after = httpx.get(f"{server}/api/ontologies/{oid}").json()
    lab = next(i for i in after["individuals"] if i["label"] == "Тестова Лабораторія")
    lab_cls = next(c for c in after["classes"] if c["label"] == "Дослідницька лабораторія")
    assert lab["class_ids"] == [lab_cls["id"]]
    assert any(r["subject_id"] == lab["id"] and r["predicate"] == "partOf" and r["object_id"] == ms_id
               for r in after["relations"])
    assert page.evaluate("window.ontoGraph.cy.edges('.rel').length") == len(after["relations"])
    # експорт OWL з інтерфейсу
    page.click("#btn-export")
    with page.expect_download() as dl:
        page.click("#export-menu button[data-fmt=owl]")
    path = tmp_path / dl.value.suggested_filename
    dl.value.save_as(path)
    g = Graph().parse(path, format="xml")
    assert len(set(g.subjects(RDF.type, OWL.NamedIndividual))) == len(after["individuals"])
    # видалення індивіда з підтвердженням
    page.fill("#side-filter", "Тестова")
    page.click("#side-list li >> text=Тестова Лабораторія")
    page.click("#props button:has-text('Видалити')")
    assert "відношеннями (1)" in page.inner_text("#modal-body")
    page.click("#modal-actions .btn.primary")
    page.wait_for_selector("#props .empty")
    final = httpx.get(f"{server}/api/ontologies/{oid}").json()
    assert all(i["label"] != "Тестова Лабораторія" for i in final["individuals"])
    assert len(final["relations"]) == len(api["relations"])
    assert not page.errors, page.errors


def test_xss_in_labels_rendered_as_text(page, server):
    oid = httpx.post(f"{server}/api/ontologies", json={"name": "<b>XSS</b>"}).json()["id"]
    evil = '<img src=x onerror="window.__xss=1">'
    httpx.post(f"{server}/api/ontologies/{oid}/individuals", json={"label": evil, "aliases": [evil]})
    page.goto(f"{server}/#/editor/{oid}")
    page.wait_for_selector("#side-list li")
    page.click("#side-list li")
    page.wait_for_selector("#props h3")
    time.sleep(0.3)
    assert page.evaluate("window.__xss === undefined")
    assert page.locator("#side-list img, #props img").count() == 0
    assert page.inner_text("#props h3") == evil
    page.goto(f"{server}/#/ontologies")
    page.wait_for_selector("#ont-table tbody tr")
    assert page.locator("#ont-table b").count() == 0
    assert not page.dialogs


def test_large_graph_renders(page, server):
    """Сценарій перевірки BUG-005 (з переліку потенційних): велика кількість індивідів."""
    oid = httpx.post(f"{server}/api/ontologies", json={"name": "Large"}).json()["id"]
    cls = httpx.post(f"{server}/api/ontologies/{oid}/classes", json={"label": "Org", "name": "Organization"}).json()["id"]
    from app.models.ontology import Individual, Relation  # noqa: F401  (див. нижче: масове створення через API)
    ids = []
    with httpx.Client(base_url=server, timeout=30) as c:
        for i in range(300):
            ids.append(c.post(f"/api/ontologies/{oid}/individuals", json={"label": f"Entity {i}", "class_ids": [cls]}).json()["id"])
        for i in range(450):
            a, b = ids[i % 300], ids[(i * 7 + 1) % 300]
            if a != b:
                c.post(f"/api/ontologies/{oid}/relations", json={"subject_id": a, "predicate": "relatedTo", "object_id": b})
    t0 = time.time()
    page.goto(f"{server}/#/editor/{oid}")
    page.wait_for_function("window.ontoGraph && window.ontoGraph.cy.nodes('.ind').length === 300", timeout=60_000)
    elapsed = time.time() - t0
    assert elapsed < 20, elapsed
    # вершини розташовано (не всі в одній точці) і граф вміщено в область перегляду
    spread = page.evaluate("""() => { const p = window.ontoGraph.cy.nodes('.ind').map(n => n.position());
        const xs = p.map(q => q.x), ys = p.map(q => q.y);
        return [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)]; }""")
    assert spread[0] > 200 and spread[1] > 200
    assert page.inner_text("#cnt-ind") == "300"
    assert not page.errors, page.errors


def test_mobile_layout_no_horizontal_scroll(browser, server):
    ctx = browser.new_context(viewport={"width": 375, "height": 812})
    pg = ctx.new_page()
    for path in ("/#/home", "/#/new", "/#/ontologies"):
        pg.goto(server + path)
        pg.wait_for_timeout(300)
        overflow = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert overflow <= 1, (path, overflow)
    ctx.close()


def test_bug011_modal_closed_on_navigation(page, server):
    """BUG-011: діалог підтвердження закривається під час навігації і не виконує дію."""
    oid = httpx.post(f"{server}/api/ontologies", json={"name": "Modal nav"}).json()["id"]
    httpx.post(f"{server}/api/ontologies/{oid}/individuals", json={"label": "Keep me"})
    page.goto(f"{server}/#/ontologies")
    page.wait_for_selector("#ont-table tbody tr")
    page.goto(f"{server}/#/editor/{oid}")
    page.wait_for_selector("#side-list li >> text=Keep me")
    page.click("#side-list li >> text=Keep me")
    page.click("#props button:has-text('Видалити')")
    page.wait_for_selector("#modal:not([hidden])")
    page.go_back()
    page.wait_for_timeout(500)
    assert page.is_hidden("#modal")
    labels = [i["label"] for i in httpx.get(f"{server}/api/ontologies/{oid}").json()["individuals"]]
    assert labels == ["Keep me"]
