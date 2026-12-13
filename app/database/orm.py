"""ORM-схема SQLite-сховища онтологій (Ontology Storage)."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class OntologyRow(Base):
    __tablename__ = "ontologies"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    query: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    base_iri: Mapped[str] = mapped_column(String(500), nullable=False)
    provider: Mapped[str] = mapped_column(String(50), default="", nullable=False)
    is_test_data: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    classes: Mapped[list["ClassRow"]] = relationship(back_populates="ontology", cascade="all, delete-orphan", passive_deletes=True)
    individuals: Mapped[list["IndividualRow"]] = relationship(back_populates="ontology", cascade="all, delete-orphan", passive_deletes=True)
    relations: Mapped[list["RelationRow"]] = relationship(back_populates="ontology", cascade="all, delete-orphan", passive_deletes=True)
    sources: Mapped[list["SourceRow"]] = relationship(back_populates="ontology", cascade="all, delete-orphan", passive_deletes=True)


class ClassRow(Base):
    __tablename__ = "classes"
    __table_args__ = (UniqueConstraint("ontology_id", "name", name="uq_class_name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ontology_id: Mapped[str] = mapped_column(ForeignKey("ontologies.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    label: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    parent_id: Mapped[str | None] = mapped_column(ForeignKey("classes.id", ondelete="SET NULL"), nullable=True)
    origin: Mapped[str] = mapped_column(String(20), default="auto", nullable=False)

    ontology: Mapped[OntologyRow] = relationship(back_populates="classes")


class IndividualRow(Base):
    __tablename__ = "individuals"
    __table_args__ = (
        UniqueConstraint("ontology_id", "local_name", name="uq_individual_local_name"),
        CheckConstraint("confidence IS NULL OR (confidence >= 0 AND confidence <= 1)", name="ck_ind_confidence"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ontology_id: Mapped[str] = mapped_column(ForeignKey("ontologies.id", ondelete="CASCADE"), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(300), nullable=False)
    local_name: Mapped[str] = mapped_column(String(100), nullable=False)
    aliases_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_method: Mapped[str | None] = mapped_column(String(200), nullable=True)
    mention_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    origin: Mapped[str] = mapped_column(String(20), default="auto", nullable=False)

    ontology: Mapped[OntologyRow] = relationship(back_populates="individuals")
    memberships: Mapped[list["MembershipRow"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    source_links: Mapped[list["IndividualSourceRow"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class MembershipRow(Base):
    """Належність індивіда до класу (rdf:type)."""
    __tablename__ = "individual_classes"

    individual_id: Mapped[str] = mapped_column(ForeignKey("individuals.id", ondelete="CASCADE"), primary_key=True)
    class_id: Mapped[str] = mapped_column(ForeignKey("classes.id", ondelete="CASCADE"), primary_key=True)


class SourceRow(Base):
    __tablename__ = "sources"
    __table_args__ = (UniqueConstraint("ontology_id", "url", name="uq_source_url"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ontology_id: Mapped[str] = mapped_column(ForeignKey("ontologies.id", ondelete="CASCADE"), nullable=False, index=True)
    url: Mapped[str] = mapped_column(String(2000), nullable=False)
    title: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    snippet: Mapped[str] = mapped_column(Text, default="", nullable=False)
    provider: Mapped[str] = mapped_column(String(50), default="", nullable=False)
    language: Mapped[str | None] = mapped_column(String(10), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="ok", nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_test_data: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    ontology: Mapped[OntologyRow] = relationship(back_populates="sources")


class IndividualSourceRow(Base):
    """Походження індивіда: у якому джерелі його виявлено."""
    __tablename__ = "individual_sources"

    individual_id: Mapped[str] = mapped_column(ForeignKey("individuals.id", ondelete="CASCADE"), primary_key=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), primary_key=True)


class RelationRow(Base):
    __tablename__ = "relations"
    __table_args__ = (
        UniqueConstraint("ontology_id", "subject_id", "predicate", "object_id", name="uq_relation_triple"),
        CheckConstraint("subject_id <> object_id", name="ck_relation_not_self"),
        CheckConstraint("kind IN ('semantic', 'associative')", name="ck_relation_kind"),
        CheckConstraint("confidence IS NULL OR (confidence >= 0 AND confidence <= 1)", name="ck_rel_confidence"),
        Index("ix_relations_object", "object_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ontology_id: Mapped[str] = mapped_column(ForeignKey("ontologies.id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id: Mapped[str] = mapped_column(ForeignKey("individuals.id", ondelete="CASCADE"), nullable=False, index=True)
    predicate: Mapped[str] = mapped_column(String(100), nullable=False)
    object_id: Mapped[str] = mapped_column(ForeignKey("individuals.id", ondelete="CASCADE"), nullable=False)
    kind: Mapped[str] = mapped_column(String(20), default="semantic", nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    method: Mapped[str | None] = mapped_column(String(200), nullable=True)
    evidence: Mapped[str] = mapped_column(Text, default="", nullable=False)
    source_id: Mapped[str | None] = mapped_column(ForeignKey("sources.id", ondelete="SET NULL"), nullable=True)
    support_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    origin: Mapped[str] = mapped_column(String(20), default="auto", nullable=False)

    ontology: Mapped[OntologyRow] = relationship(back_populates="relations")


class JobRow(Base):
    """AUD-017: знімок стану фонової задачі (переживає перезапуск сервера)."""
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), index=True)
    data: Mapped[str] = mapped_column(Text)  # JSON-знімок задачі
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
