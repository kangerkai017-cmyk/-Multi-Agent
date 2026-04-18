from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from operator import add
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Iterator, Literal, Sequence, TypeVar

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


StructuredModelT = TypeVar("StructuredModelT", bound=BaseModel)

load_dotenv()


@dataclass(frozen=True)
class DemoConfig:
    supervisor_model_name: str = os.getenv("SUPERVISOR_MODEL_NAME", "qwen3.5")
    supervisor_base_url: str = os.getenv(
        "SUPERVISOR_BASE_URL",
        "http://127.0.0.1:1234",
    )
    supervisor_api_key: str = os.getenv("SUPERVISOR_API_KEY", "lm-studio")

    # Subgraph models use independent OpenAI-compatible configs.
    # If a subgraph base_url is left empty, it falls back to the supervisor LLM.
    contract_model_name: str = os.getenv("CONTRACT_MODEL_NAME", "gpt-4")
    contract_base_url: str = os.getenv("CONTRACT_BASE_URL", "https://api.openai-hk.com/v1")
    contract_api_key: str = os.getenv("CONTRACT_API_KEY", "")

    safety_model_name: str = os.getenv("SAFETY_MODEL_NAME", "gpt-4o-mini")
    safety_base_url: str = os.getenv("SAFETY_BASE_URL", "https://api.openai-hk.com/v1")
    safety_api_key: str = os.getenv("SAFETY_API_KEY", "")

    arbiter_model_name: str = os.getenv("ARBITER_MODEL_NAME", "deepseek-r1")
    arbiter_base_url: str = os.getenv("ARBITER_BASE_URL", "https://api.openai-hk.com/v1")
    arbiter_api_key: str = os.getenv("ARBITER_API_KEY", "")

    contract_kb_url: str = os.getenv("CONTRACT_KB_URL", "kb/contract_kb.md")
    safety_kb_url: str = os.getenv("SAFETY_KB_URL", "kb/safety_kb.md")
    arbiter_kb_url: str = os.getenv("ARBITER_KB_URL", "kb/arbiter_kb.md")
    report_output_dir: str = os.getenv("REPORT_OUTPUT_DIR", "reports")
    checkpoint_db_path: str = os.getenv("CHECKPOINT_DB_PATH", "data/agent_memory.db")
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL", "http://127.0.0.1:1234")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "lm-studio")
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "text-embedding-nomic-embed-text-v1.5",
    )
    summary_message_threshold: int = int(os.getenv("SUMMARY_MESSAGE_THRESHOLD", "10"))
    recent_message_window: int = int(os.getenv("RECENT_MESSAGE_WINDOW", "6"))


class SupervisorState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    opinions: Annotated[list[dict[str, Any]], add]
    reports: Annotated[list[dict[str, Any]], add]
    compliance_checks: Annotated[list[dict[str, Any]], add]
    next: str
    task_for_worker: str
    route_reason: str
    final_response: str
    final_report_path: str
    clarification_question: str
    fail_safe_reason: str
    arbiter_result: dict[str, Any]


class DomainSubgraphState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    task: str
    kb_context: str
    retrieved_chunks: list[dict[str, Any]]
    opinion: dict[str, Any]
    report: dict[str, Any]
    compliance_check: dict[str, Any]


class ArbiterSubgraphState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    task: str
    kb_context: str
    retrieved_chunks: list[dict[str, Any]]
    opinions: list[dict[str, Any]]
    arbiter_result: dict[str, Any]
    report: dict[str, Any]
    compliance_check: dict[str, Any]


class RouteDecision(BaseModel):
    next: Literal[
        "contract_risk_subgraph",
        "safety_plan_subgraph",
        "arbiter_subgraph",
        "NEED_CLARIFICATION",
        "MULTI_CAST",
        "FAIL_SAFE",
        "FINISH",
    ] = Field(description="Next supervisor action.")
    route_reason: str = Field(
        default="",
        description="Why this routing decision was selected.",
    )
    task_for_worker: str = Field(
        default="",
        description="Focused handoff task for the selected subgraph.",
    )
    clarification_question: str = Field(
        default="",
        description="Single question for the user when next=NEED_CLARIFICATION.",
    )
    fail_safe_reason: str = Field(
        default="",
        description="Why the router could not safely continue when next=FAIL_SAFE.",
    )
    final_response: str = Field(
        default="",
        description="Final response when next=FINISH.",
    )


class DomainOpinion(BaseModel):
    summary: str = Field(description="Short summary of the finding.")
    risk_level: Literal["low", "medium", "high", "critical"] = Field(
        description="Risk level."
    )
    position: str = Field(
        description="The subgraph's position or recommendation."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Evidence list, including policy, clauses, or observations.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score from 0 to 1.",
    )
    needs_arbitration: bool = Field(
        description="Whether this opinion believes arbitration is needed."
    )
    requires_human_review: bool = Field(
        description="Whether this opinion already requires manual review."
    )
    recommended_next_agent: Literal["FINISH", "arbiter_subgraph"] = Field(
        description="Recommended next agent."
    )
    handoff_task: str = Field(
        default="",
        description="Focused handoff task when arbitration is recommended.",
    )
    cited_sources: list[str] = Field(
        default_factory=list,
        description="Source identifiers from retrieved KB chunks that support this opinion.",
    )


class ArbiterDecision(BaseModel):
    conflict_detected: bool = Field(description="Whether a conflict exists.")
    decision_status: Literal["RESOLVED", "UNRESOLVED", "ESCALATE_TO_HUMAN"] = Field(
        description="Arbiter decision status."
    )
    final_decision: str = Field(
        description="Decision after comparing all opinions."
    )
    rationale: str = Field(
        description="Reasoning based on the received opinions and policy."
    )
    winning_basis: list[str] = Field(
        default_factory=list,
        description="Basis for the final decision.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Missing information when decision_status is UNRESOLVED.",
    )
    safe_fallback: str = Field(
        default="",
        description="Conservative fallback when automation should not continue.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score from 0 to 1.",
    )
    cited_sources: list[str] = Field(
        default_factory=list,
        description="Source identifiers from retrieved KB chunks or domain opinions used in the decision.",
    )


class RetrievedChunk(TypedDict):
    source_id: str
    title: str
    content: str
    score: float


class ReportOutput(TypedDict):
    agent_name: str
    report_markdown: str
    cited_sources: list[str]
    file_path: str


class ComplianceCheckOutput(TypedDict):
    agent_name: str
    overall_status: str
    checklist: list[dict[str, str]]
    report_markdown: str
    file_path: str


def _chroma_results_to_chunks(results: dict[str, Any]) -> list[RetrievedChunk]:
    documents = results.get("documents", [[]])
    metadatas = results.get("metadatas", [[]])
    distances = results.get("distances", [[]])
    if not documents or not documents[0]:
        return []

    chunks: list[RetrievedChunk] = []
    docs = documents[0]
    metas = metadatas[0] if metadatas else [{} for _ in docs]
    dists = distances[0] if distances else [0.0 for _ in docs]
    for document, metadata, distance in zip(docs, metas, dists):
        score = 1 - float(distance or 0)
        chunks.append(
            {
                "source_id": str(metadata.get("source_id", "unknown")),
                "title": str(metadata.get("title", metadata.get("kind", "Memory"))),
                "content": str(document),
                "score": round(score, 4),
            }
        )
    return chunks


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    def __init__(self, db_path: str) -> None:
        super().__init__()
        self.db_path = str(db_path)
        self.lock = threading.RLock()
        self._ensure_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_tables(self) -> None:
        db_file = Path(self.db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    checkpoint_type TEXT NOT NULL,
                    checkpoint_blob BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );
                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    blob_type TEXT NOT NULL,
                    blob_value BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );
                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    value_type TEXT NOT NULL,
                    value_blob BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );
                """
            )
            conn.commit()

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(str(current).split(".")[0])
        next_v = current_v + 1
        return f"{next_v:032}.{uuid.uuid4().hex[:16]}"

    def _serialize(self, value: Any) -> tuple[str, bytes]:
        return self.serde.dumps_typed(value)

    def _deserialize(self, type_name: str, value: bytes) -> Any:
        return self.serde.loads_typed((type_name, value))

    def _load_blobs(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        channel_values: dict[str, Any] = {}
        for channel, version in versions.items():
            row = conn.execute(
                """
                SELECT blob_type, blob_value
                FROM checkpoint_blobs
                WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                """,
                (thread_id, checkpoint_ns, channel, str(version)),
            ).fetchone()
            if row and row["blob_type"] != "empty":
                channel_values[channel] = self._deserialize(
                    row["blob_type"],
                    row["blob_value"],
                )
        return channel_values

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self.lock, self._connect() as conn:
            if checkpoint_id:
                row = conn.execute(
                    """
                    SELECT *
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT *
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY created_at DESC, checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if row is None:
                return None

            checkpoint = self._deserialize(
                row["checkpoint_type"],
                row["checkpoint_blob"],
            )
            metadata = self._deserialize(
                row["metadata_type"],
                row["metadata_blob"],
            )
            writes_rows = conn.execute(
                """
                SELECT task_id, idx, channel, value_type, value_blob
                FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY idx ASC
                """,
                (thread_id, checkpoint_ns, row["checkpoint_id"]),
            ).fetchall()
            pending_writes = [
                (
                    write_row["task_id"],
                    write_row["channel"],
                    self._deserialize(write_row["value_type"], write_row["value_blob"]),
                )
                for write_row in writes_rows
            ]
            checkpoint = {
                **checkpoint,
                "channel_values": self._load_blobs(
                    conn,
                    thread_id,
                    checkpoint_ns,
                    checkpoint["channel_versions"],
                ),
            }
            parent_config = None
            if row["parent_checkpoint_id"]:
                parent_config = {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": row["parent_checkpoint_id"],
                    }
                }
            return CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": row["checkpoint_id"],
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                pending_writes=pending_writes,
                parent_config=parent_config,
            )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        with self.lock, self._connect() as conn:
            query = "SELECT * FROM checkpoints"
            conditions: list[str] = []
            params: list[Any] = []
            if config:
                conditions.append("thread_id = ?")
                params.append(config["configurable"]["thread_id"])
                if checkpoint_ns := config["configurable"].get("checkpoint_ns"):
                    conditions.append("checkpoint_ns = ?")
                    params.append(checkpoint_ns)
                if checkpoint_id := get_checkpoint_id(config):
                    conditions.append("checkpoint_id = ?")
                    params.append(checkpoint_id)
            if before and (before_id := get_checkpoint_id(before)):
                conditions.append("checkpoint_id < ?")
                params.append(before_id)
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            query += " ORDER BY created_at DESC, checkpoint_id DESC"
            if limit is not None:
                query += f" LIMIT {int(limit)}"

            for row in conn.execute(query, params).fetchall():
                metadata = self._deserialize(
                    row["metadata_type"],
                    row["metadata_blob"],
                )
                if filter and not all(metadata.get(key) == value for key, value in filter.items()):
                    continue
                checkpoint = self._deserialize(
                    row["checkpoint_type"],
                    row["checkpoint_blob"],
                )
                checkpoint = {
                    **checkpoint,
                    "channel_values": self._load_blobs(
                        conn,
                        row["thread_id"],
                        row["checkpoint_ns"],
                        checkpoint["channel_versions"],
                    ),
                }
                writes_rows = conn.execute(
                    """
                    SELECT task_id, channel, value_type, value_blob
                    FROM checkpoint_writes
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    ORDER BY idx ASC
                    """,
                    (row["thread_id"], row["checkpoint_ns"], row["checkpoint_id"]),
                ).fetchall()
                pending_writes = [
                    (
                        write_row["task_id"],
                        write_row["channel"],
                        self._deserialize(write_row["value_type"], write_row["value_blob"]),
                    )
                    for write_row in writes_rows
                ]
                parent_config = None
                if row["parent_checkpoint_id"]:
                    parent_config = {
                        "configurable": {
                            "thread_id": row["thread_id"],
                            "checkpoint_ns": row["checkpoint_ns"],
                            "checkpoint_id": row["parent_checkpoint_id"],
                        }
                    }
                yield CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": row["thread_id"],
                            "checkpoint_ns": row["checkpoint_ns"],
                            "checkpoint_id": row["checkpoint_id"],
                        }
                    },
                    checkpoint=checkpoint,
                    metadata=metadata,
                    pending_writes=pending_writes,
                    parent_config=parent_config,
                )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        values = c.pop("channel_values")
        checkpoint_type, checkpoint_blob = self._serialize(c)
        metadata_type, metadata_blob = self._serialize(
            get_checkpoint_metadata(config, metadata)
        )
        with self.lock, self._connect() as conn:
            for channel, version in new_versions.items():
                if channel in values:
                    blob_type, blob_value = self._serialize(values[channel])
                else:
                    blob_type, blob_value = ("empty", b"")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, blob_type, blob_value)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        channel,
                        str(version),
                        blob_type,
                        blob_value,
                    ),
                )

            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                 checkpoint_type, checkpoint_blob, metadata_type, metadata_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    config["configurable"].get("checkpoint_id"),
                    checkpoint_type,
                    checkpoint_blob,
                    metadata_type,
                    metadata_blob,
                ),
            )
            conn.commit()
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        with self.lock, self._connect() as conn:
            for idx, (channel, value) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                value_type, value_blob = self._serialize(value)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, value_type, value_blob, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_idx,
                        channel,
                        value_type,
                        value_blob,
                        task_path,
                    ),
                )
            conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self.lock, self._connect() as conn:
            conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            conn.commit()

    def delete_for_runs(self, run_ids: Sequence[str]) -> None:
        if not run_ids:
            return
        with self.lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT thread_id, checkpoint_ns, checkpoint_id, metadata_type, metadata_blob FROM checkpoints"
            ).fetchall()
            for row in rows:
                metadata = self._deserialize(row["metadata_type"], row["metadata_blob"])
                if metadata.get("run_id") in run_ids:
                    conn.execute(
                        """
                        DELETE FROM checkpoint_writes
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                        """,
                        (row["thread_id"], row["checkpoint_ns"], row["checkpoint_id"]),
                    )
                    conn.execute(
                        """
                        DELETE FROM checkpoints
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                        """,
                        (row["thread_id"], row["checkpoint_ns"], row["checkpoint_id"]),
                    )
            conn.commit()

    def copy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        with self.lock, self._connect() as conn:
            for row in conn.execute(
                "SELECT * FROM checkpoints WHERE thread_id = ?",
                (source_thread_id,),
            ).fetchall():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     checkpoint_type, checkpoint_blob, metadata_type, metadata_blob, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_thread_id,
                        row["checkpoint_ns"],
                        row["checkpoint_id"],
                        row["parent_checkpoint_id"],
                        row["checkpoint_type"],
                        row["checkpoint_blob"],
                        row["metadata_type"],
                        row["metadata_blob"],
                        row["created_at"],
                    ),
                )
            for row in conn.execute(
                "SELECT * FROM checkpoint_blobs WHERE thread_id = ?",
                (source_thread_id,),
            ).fetchall():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, blob_type, blob_value)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_thread_id,
                        row["checkpoint_ns"],
                        row["channel"],
                        row["version"],
                        row["blob_type"],
                        row["blob_value"],
                    ),
                )
            for row in conn.execute(
                "SELECT * FROM checkpoint_writes WHERE thread_id = ?",
                (source_thread_id,),
            ).fetchall():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, value_type, value_blob, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_thread_id,
                        row["checkpoint_ns"],
                        row["checkpoint_id"],
                        row["task_id"],
                        row["idx"],
                        row["channel"],
                        row["value_type"],
                        row["value_blob"],
                        row["task_path"],
                    ),
                )
            conn.commit()

    def prune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        with self.lock, self._connect() as conn:
            for thread_id in thread_ids:
                if strategy == "delete":
                    self.delete_thread(thread_id)
                    continue
                namespaces = conn.execute(
                    "SELECT DISTINCT checkpoint_ns FROM checkpoints WHERE thread_id = ?",
                    (thread_id,),
                ).fetchall()
                for namespace_row in namespaces:
                    checkpoint_ns = namespace_row["checkpoint_ns"]
                    latest = conn.execute(
                        """
                        SELECT checkpoint_id
                        FROM checkpoints
                        WHERE thread_id = ? AND checkpoint_ns = ?
                        ORDER BY created_at DESC, checkpoint_id DESC
                        LIMIT 1
                        """,
                        (thread_id, checkpoint_ns),
                    ).fetchone()
                    latest_id = latest["checkpoint_id"] if latest else None
                    conn.execute(
                        """
                        DELETE FROM checkpoint_writes
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id != ?
                        """,
                        (thread_id, checkpoint_ns, latest_id),
                    )
                    conn.execute(
                        """
                        DELETE FROM checkpoints
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id != ?
                        """,
                        (thread_id, checkpoint_ns, latest_id),
                    )
            conn.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)

    async def adelete_for_runs(self, run_ids: Sequence[str]) -> None:
        self.delete_for_runs(run_ids)

    async def acopy_thread(self, source_thread_id: str, target_thread_id: str) -> None:
        self.copy_thread(source_thread_id, target_thread_id)

    async def aprune(
        self,
        thread_ids: Sequence[str],
        *,
        strategy: str = "keep_latest",
    ) -> None:
        self.prune(thread_ids, strategy=strategy)


class LocalMemoryStore:
    def __init__(self, config: DemoConfig, checkpointer: SQLiteCheckpointSaver) -> None:
        self.config = config
        self.checkpointer = checkpointer
        self.db_path = Path(config.checkpoint_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_path = Path(config.chroma_persist_dir)
        if not self.chroma_path.is_absolute():
            self.chroma_path = Path.cwd() / self.chroma_path
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._ensure_tables()
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.embedding_function = OpenAIEmbeddingFunction(
            api_key=config.embedding_api_key,
            api_base=_normalize_openai_base_url(config.embedding_base_url),
            model_name=config.embedding_model_name,
        )
        self.kb_collection = self.client.get_or_create_collection(
            name="kb_documents",
            embedding_function=self.embedding_function,
        )
        self.memory_collection = self.client.get_or_create_collection(
            name="session_memory",
            embedding_function=self.embedding_function,
        )
        self.vector_index_ready = False

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_tables(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_index (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_summary_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active'
                );
                CREATE TABLE IF NOT EXISTS session_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    message_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    source_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS process_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    checkpoint_id TEXT,
                    created_at TEXT NOT NULL,
                    source_id TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def ensure_thread(self, thread_id: str) -> None:
        now = datetime.now().isoformat()
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_index (thread_id, title, created_at, updated_at, status)
                VALUES (?, ?, ?, ?, 'active')
                ON CONFLICT(thread_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    status = 'active'
                """,
                (thread_id, thread_id, now, now),
            )
            conn.commit()

    def touch_thread(self, thread_id: str) -> None:
        self.ensure_thread(thread_id)

    def list_sessions(self, limit: int = 20) -> list[sqlite3.Row]:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT thread_id, title, created_at, updated_at, last_summary_at, status
                FROM session_index
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def thread_exists(self, thread_id: str) -> bool:
        with self.lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM session_index WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            return row is not None

    def forget_thread(self, thread_id: str) -> None:
        with self.lock, self._connect() as conn:
            conn.execute("DELETE FROM session_summaries WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM process_summaries WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM session_index WHERE thread_id = ?", (thread_id,))
            conn.commit()
        self.checkpointer.delete_thread(thread_id)
        try:
            self.memory_collection.delete(where={"thread_id": thread_id})
        except Exception:
            pass

    def latest_session_summary(self, thread_id: str) -> sqlite3.Row | None:
        with self.lock, self._connect() as conn:
            return conn.execute(
                """
                SELECT id, summary, message_count, created_at, source_id
                FROM session_summaries
                WHERE thread_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()

    def save_session_summary(
        self,
        thread_id: str,
        summary: str,
        message_count: int,
    ) -> str:
        self.ensure_thread(thread_id)
        created_at = datetime.now().isoformat()
        source_id = f"session-summary:{thread_id}:{uuid.uuid4().hex[:12]}"
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_summaries (thread_id, summary, message_count, created_at, source_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, summary, message_count, created_at, source_id),
            )
            conn.execute(
                """
                UPDATE session_index
                SET updated_at = ?, last_summary_at = ?
                WHERE thread_id = ?
                """,
                (created_at, created_at, thread_id),
            )
            conn.commit()
        self.memory_collection.upsert(
            ids=[source_id],
            documents=[summary],
            metadatas=[
                {
                    "thread_id": thread_id,
                    "kind": "session_summary",
                    "source_id": source_id,
                    "created_at": created_at,
                    "title": "Session summary",
                }
            ],
        )
        return source_id

    def save_process_summary(
        self,
        thread_id: str,
        summary: str,
        checkpoint_id: str | None,
    ) -> str:
        self.ensure_thread(thread_id)
        created_at = datetime.now().isoformat()
        source_id = f"process-summary:{thread_id}:{uuid.uuid4().hex[:12]}"
        with self.lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO process_summaries (thread_id, summary, checkpoint_id, created_at, source_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, summary, checkpoint_id, created_at, source_id),
            )
            conn.execute(
                "UPDATE session_index SET updated_at = ? WHERE thread_id = ?",
                (created_at, thread_id),
            )
            conn.commit()
        self.memory_collection.upsert(
            ids=[source_id],
            documents=[summary],
            metadatas=[
                {
                    "thread_id": thread_id,
                    "kind": "process_summary",
                    "source_id": source_id,
                    "created_at": created_at,
                    "checkpoint_id": checkpoint_id or "",
                    "title": "Process summary",
                }
            ],
        )
        return source_id

    def search_memory(self, thread_id: str, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        try:
            results = self.memory_collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"thread_id": thread_id},
            )
        except Exception:
            return []
        return _chroma_results_to_chunks(results)

    def ensure_kb_index(self) -> None:
        kb_specs = [
            ("contract_risk", self.config.contract_kb_url),
            ("safety_plan", self.config.safety_kb_url),
            ("arbiter", self.config.arbiter_kb_url),
        ]
        try:
            for domain_name, kb_url in kb_specs:
                raw_text = _lookup_knowledge_base(domain_name=domain_name, query="", kb_url=kb_url)
                chunks = _chunk_markdown_kb(raw_text, source_prefix=domain_name)
                if not chunks:
                    continue
                self.kb_collection.upsert(
                    ids=[chunk["source_id"] for chunk in chunks],
                    documents=[chunk["content"] for chunk in chunks],
                    metadatas=[
                        {
                            "domain": domain_name,
                            "title": chunk["title"],
                            "source_id": chunk["source_id"],
                        }
                        for chunk in chunks
                    ],
                )
            self.vector_index_ready = True
        except Exception:
            self.vector_index_ready = False

    def search_kb(self, domain_name: str, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        if not self.vector_index_ready:
            return []
        try:
            results = self.kb_collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"domain": domain_name},
            )
        except Exception:
            return []
        return _chroma_results_to_chunks(results)


def _normalize_openai_base_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/v1"):
        return value
    return f"{value}/v1"


def _build_chat_model(model_name: str, base_url: str, api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_name,
        base_url=_normalize_openai_base_url(base_url),
        api_key=api_key,
        temperature=0,
    )


def _build_subgraph_model(
    model_name: str,
    base_url: str,
    fallback_model: ChatOpenAI,
    api_key: str,
) -> ChatOpenAI:
    if model_name and base_url:
        return _build_chat_model(model_name=model_name, base_url=base_url, api_key=api_key)
    return fallback_model


def _latest_user_message(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _extract_thread_id(config: RunnableConfig | None) -> str:
    if not config:
        return ""
    return str(config.get("configurable", {}).get("thread_id", ""))


def _is_session_summary_message(message: BaseMessage) -> bool:
    return isinstance(message, SystemMessage) and str(message.content).startswith(
        "Session summary:"
    )


def _recent_conversation_messages(
    messages: list[BaseMessage],
    recent_window: int,
) -> list[BaseMessage]:
    return [message for message in messages if not _is_session_summary_message(message)][
        -recent_window:
    ]


def _build_conversation_context(
    messages: list[BaseMessage],
    summary_text: str,
    recent_window: int,
) -> list[BaseMessage]:
    context: list[BaseMessage] = []
    if summary_text.strip():
        context.append(SystemMessage(content=f"Session summary:\n{summary_text}"))
    context.extend(_recent_conversation_messages(messages, recent_window))
    return context


def _lookup_knowledge_base(domain_name: str, query: str, kb_url: str) -> str:
    if not kb_url:
        return (
            f"[{domain_name} knowledge base placeholder]\n"
            "No knowledge base URL configured yet.\n"
            f"Use the task text as the current source of truth:\n{query}"
        )
    candidate_path = Path(kb_url)
    if not candidate_path.is_absolute():
        candidate_path = Path.cwd() / candidate_path
    if candidate_path.exists() and candidate_path.is_file():
        return candidate_path.read_text(encoding="utf-8")
    return (
        f"[{domain_name} knowledge base placeholder]\n"
        f"Configured KB URL: {kb_url}\n"
        "Wire your retrieval logic here. For now, this demo does not fetch remote data."
    )


def _tokenize(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if len(token) >= 3
    }


def _chunk_markdown_kb(raw_text: str, source_prefix: str) -> list[RetrievedChunk]:
    lines = raw_text.splitlines()
    heading = "General"
    chunks: list[RetrievedChunk] = []
    buffer: list[str] = []
    source_index = 1

    def flush_buffer() -> None:
        nonlocal buffer, source_index
        content = "\n".join(line.strip() for line in buffer if line.strip()).strip()
        if not content:
            buffer = []
            return
        chunks.append(
            {
                "source_id": f"{source_prefix}:{source_index}",
                "title": heading,
                "content": content,
                "score": 0.0,
            }
        )
        source_index += 1
        buffer = []

    for raw_line in lines:
        line = raw_line.rstrip()
        if line.startswith("#"):
            flush_buffer()
            heading = line.lstrip("#").strip() or heading
            continue
        if re.match(r"^\d+\.\s+", line.strip()) or line.strip().startswith("- "):
            flush_buffer()
            buffer = [line]
            flush_buffer()
            continue
        if not line.strip():
            flush_buffer()
            continue
        buffer.append(line)

    flush_buffer()
    return chunks


def _retrieve_relevant_chunks(
    domain_name: str,
    query: str,
    kb_url: str,
    memory_store: LocalMemoryStore | None = None,
    thread_id: str = "",
    top_k: int = 4,
) -> tuple[str, list[RetrievedChunk]]:
    if memory_store is not None:
        kb_chunks = memory_store.search_kb(domain_name=domain_name, query=query, top_k=top_k)
        memory_chunks = (
            memory_store.search_memory(thread_id=thread_id, query=query, top_k=2)
            if thread_id
            else []
        )
        selected = kb_chunks + memory_chunks
        if selected:
            kb_context = "\n\n".join(
                f"[{item['source_id']}] {item['title']}\n{item['content']}"
                for item in selected
            )
            return kb_context, selected

    raw_text = _lookup_knowledge_base(domain_name=domain_name, query=query, kb_url=kb_url)
    chunks = _chunk_markdown_kb(raw_text, source_prefix=domain_name)
    if not chunks:
        return raw_text, []

    query_tokens = _tokenize(query)
    scored_chunks: list[RetrievedChunk] = []
    for chunk in chunks:
        chunk_tokens = _tokenize(f"{chunk['title']}\n{chunk['content']}")
        overlap = len(query_tokens & chunk_tokens)
        denominator = max(len(query_tokens), 1)
        lexical_score = overlap / denominator
        fuzzy_score = SequenceMatcher(
            None,
            query.lower(),
            f"{chunk['title']} {chunk['content']}".lower(),
        ).ratio()
        score = lexical_score * 0.8 + fuzzy_score * 0.2
        scored_chunks.append({**chunk, "score": round(score, 4)})

    ranked = sorted(scored_chunks, key=lambda item: item["score"], reverse=True)
    selected = ranked[:top_k]
    if all(item["score"] == 0 for item in selected):
        selected = ranked[: min(2, len(ranked))]

    kb_context = "\n\n".join(
        (
            f"[{item['source_id']}] {item['title']}\n"
            f"{item['content']}"
        )
        for item in selected
    )
    return kb_context, selected


def _format_opinion_message(agent_name: str, opinion: dict[str, Any]) -> str:
    evidence = opinion.get("evidence", [])
    evidence_text = "\n".join(f"- {item}" for item in evidence) if evidence else "- None"
    cited_sources = opinion.get("cited_sources", [])
    cited_sources_text = (
        "\n".join(f"- {item}" for item in cited_sources) if cited_sources else "- None"
    )
    return (
        f"{agent_name} opinion\n"
        f"summary: {opinion.get('summary', '')}\n"
        f"risk_level: {opinion.get('risk_level', '')}\n"
        f"position: {opinion.get('position', '')}\n"
        f"needs_arbitration: {opinion.get('needs_arbitration', False)}\n"
        f"requires_human_review: {opinion.get('requires_human_review', False)}\n"
        f"recommended_next_agent: {opinion.get('recommended_next_agent', '')}\n"
        f"confidence: {opinion.get('confidence', 0)}\n"
        "evidence:\n"
        f"{evidence_text}\n"
        "cited_sources:\n"
        f"{cited_sources_text}"
    )


def _format_arbiter_message(result: dict[str, Any]) -> str:
    basis = result.get("winning_basis", [])
    basis_text = "\n".join(f"- {item}" for item in basis) if basis else "- None"
    missing = result.get("missing_information", [])
    missing_text = "\n".join(f"- {item}" for item in missing) if missing else "- None"
    cited_sources = result.get("cited_sources", [])
    cited_sources_text = (
        "\n".join(f"- {item}" for item in cited_sources) if cited_sources else "- None"
    )
    return (
        "arbiter decision\n"
        f"conflict_detected: {result.get('conflict_detected', False)}\n"
        f"decision_status: {result.get('decision_status', '')}\n"
        f"final_decision: {result.get('final_decision', '')}\n"
        f"rationale: {result.get('rationale', '')}\n"
        f"safe_fallback: {result.get('safe_fallback', '')}\n"
        f"confidence: {result.get('confidence', 0)}\n"
        "winning_basis:\n"
        f"{basis_text}\n"
        "missing_information:\n"
        f"{missing_text}\n"
        "cited_sources:\n"
        f"{cited_sources_text}"
    )


def _supervisor_summary_payload(state: SupervisorState) -> str:
    payload = {
        "opinions": state.get("opinions", []),
        "reports": state.get("reports", []),
        "compliance_checks": state.get("compliance_checks", []),
        "arbiter_result": state.get("arbiter_result"),
        "route_reason": state.get("route_reason", ""),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _reports_digest(state: SupervisorState) -> str:
    reports = state.get("reports", [])
    if not reports:
        return "No subgraph reports available."
    parts: list[str] = []
    for report in reports:
        markdown = str(report.get("report_markdown", "")).strip()
        preview = markdown if len(markdown) <= 600 else f"{markdown[:597]}..."
        cited = report.get("cited_sources", [])
        cited_text = ", ".join(cited) if cited else "None"
        parts.append(
            f"Agent: {report.get('agent_name', '')}\n"
            f"Cited sources: {cited_text}\n"
            f"Report excerpt:\n{preview}"
        )
    return "\n\n".join(parts)


def _aggregated_source_list(state: SupervisorState) -> list[str]:
    ordered_sources: list[str] = []
    seen: set[str] = set()
    valid_sources: set[str] = set()
    for report in state.get("reports", []):
        for source in report.get("cited_sources", []):
            if isinstance(source, str) and ":" in source:
                valid_sources.add(source)
    for opinion in state.get("opinions", []):
        for source in opinion.get("cited_sources", []):
            if isinstance(source, str) and ":" in source:
                valid_sources.add(source)
    arbiter_result = state.get("arbiter_result") or {}
    for source in arbiter_result.get("cited_sources", []):
        if isinstance(source, str) and ":" in source:
            valid_sources.add(source)

    def maybe_add(source: Any) -> None:
        if not isinstance(source, str):
            return
        normalized = source.strip()
        if not normalized or ":" not in normalized:
            return
        if valid_sources and normalized not in valid_sources:
            return
        if normalized not in seen:
            seen.add(normalized)
            ordered_sources.append(normalized)

    for opinion in state.get("opinions", []):
        for source in opinion.get("cited_sources", []):
            maybe_add(source)
    for source in arbiter_result.get("cited_sources", []):
        maybe_add(source)
    for report in state.get("reports", []):
        for source in report.get("cited_sources", []):
            maybe_add(source)
    return ordered_sources


def _messages_transcript(messages: list[BaseMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        if _is_session_summary_message(message):
            continue
        role = message.__class__.__name__.replace("Message", "").lower()
        parts.append(f"{role}: {message.content}")
    return "\n".join(parts)


def _summarize_session_memory(
    model: ChatOpenAI,
    existing_summary: str,
    messages_to_compress: list[BaseMessage],
) -> str:
    transcript = _messages_transcript(messages_to_compress)
    if not transcript.strip():
        return existing_summary
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Summarize the conversation for future turns. Preserve confirmed facts, "
                    "open questions, user preferences, risk signals, and pending actions. "
                    "Keep it concise and operational. Do not add facts."
                )
            ),
            HumanMessage(
                content=(
                    f"Existing summary:\n{existing_summary or 'None'}\n\n"
                    f"New conversation content:\n{transcript}"
                )
            ),
        ]
    )
    return str(response.content).strip()


def _summarize_process_memory(model: ChatOpenAI, state: SupervisorState) -> str:
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Summarize only the important workflow state for later recovery. "
                    "Include routing outcome, domain opinions, arbitration result, and "
                    "manual-review requirements. Keep it short and factual."
                )
            ),
            HumanMessage(content=_supervisor_summary_payload(state)),
        ]
    )
    return str(response.content).strip()


def _is_complete_final_report(markdown: str) -> bool:
    required_sections = [
        "# Final Review Report",
        "## Workflow Summary",
        "## Subgraph Report Abstracts",
        "## Consolidated Findings",
        "## Cited Sources",
        "## Recommended Next Step",
    ]
    if not markdown.strip():
        return False
    if any(section not in markdown for section in required_sections):
        return False
    if len(markdown.strip()) < 500:
        return False
    return True


def _deterministic_final_report(state: SupervisorState) -> str:
    workflow_lines = []
    if state.get("route_reason"):
        workflow_lines.append(state["route_reason"])
    if state.get("opinions"):
        workflow_lines.append(f"Collected {len(state['opinions'])} domain opinion(s).")
    if state.get("arbiter_result"):
        workflow_lines.append(
            f"Arbiter status: {state['arbiter_result'].get('decision_status', 'unknown')}."
        )
    workflow_summary = " ".join(workflow_lines) or "Workflow completed without a saved route summary."

    subgraph_paragraphs: list[str] = []
    for opinion in state.get("opinions", []):
        subgraph_paragraphs.append(
            (
                f"**{opinion.get('agent_name', 'subgraph')}:** "
                f"{opinion.get('summary', 'No summary provided.')} "
                f"Risk level: {opinion.get('risk_level', 'unknown')}. "
                f"Position: {opinion.get('position', 'No position provided.')} "
                f"Confidence: {opinion.get('confidence', 0)}."
            )
        )
    arbiter = state.get("arbiter_result") or {}
    if arbiter:
        subgraph_paragraphs.append(
            (
                "**arbiter_subgraph:** "
                f"{arbiter.get('final_decision', 'No final decision provided.')} "
                f"Status: {arbiter.get('decision_status', 'unknown')}. "
                f"Confidence: {arbiter.get('confidence', 0)}."
            )
        )
    subgraph_section = "\n\n".join(subgraph_paragraphs) or "No subgraph outputs available."

    consolidated: list[str] = []
    for opinion in state.get("opinions", []):
        consolidated.append(
            f"- {opinion.get('agent_name', 'subgraph')}: {opinion.get('summary', 'No summary provided.')}"
        )
    if arbiter:
        consolidated.append(
            f"- arbiter_subgraph: {arbiter.get('final_decision', 'No final decision provided.')}"
        )
        fallback = arbiter.get("safe_fallback")
        if fallback:
            consolidated.append(f"- Safe fallback: {fallback}")
    consolidated_section = "\n".join(consolidated) or "- No consolidated findings available."

    sources = _aggregated_source_list(state)
    sources_section = "\n".join(f"- {item}" for item in sources) if sources else "- None"

    recommended_next_step = "- Continue with manual review." if arbiter.get(
        "decision_status"
    ) == "ESCALATE_TO_HUMAN" else "- Follow the subgraph recommendations and cited controls."

    return (
        "# Final Review Report\n\n"
        "## Workflow Summary\n\n"
        f"{workflow_summary}\n\n"
        "## Subgraph Report Abstracts\n\n"
        f"{subgraph_section}\n\n"
        "## Consolidated Findings\n\n"
        f"{consolidated_section}\n\n"
        "## Cited Sources\n\n"
        f"{sources_section}\n\n"
        "## Recommended Next Step\n\n"
        f"{recommended_next_step}\n"
    )


def _slugify_filename(value: str, max_length: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    if not slug:
        slug = "report"
    return slug[:max_length].rstrip("-") or "report"


def _write_markdown_report(config: DemoConfig, prefix: str, task: str, content: str) -> str:
    output_dir = Path(config.report_output_dir)
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{prefix}-{timestamp}-{_slugify_filename(task)}.md"
    report_path = output_dir / filename
    report_path.write_text(content, encoding="utf-8")
    return str(report_path)


def _extract_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    if text.startswith("{") or text.startswith("["):
        return text
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if match:
        return match.group(1)
    raise ValueError(f"No JSON object found in model output: {raw_text!r}")


def _coerce_route_decision_from_text(raw_text: str) -> RouteDecision:
    text = raw_text.strip()
    route_patterns = [
        "contract_risk_subgraph",
        "safety_plan_subgraph",
        "arbiter_subgraph",
        "NEED_CLARIFICATION",
        "MULTI_CAST",
        "FAIL_SAFE",
        "FINISH",
    ]
    selected_next = "FAIL_SAFE"
    for route_name in route_patterns:
        if re.search(rf"\b{re.escape(route_name)}\b", text, flags=re.IGNORECASE):
            selected_next = route_name
            break

    clarification_question = ""
    if selected_next == "NEED_CLARIFICATION":
        lines = [line.strip("- ").strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            if "?" in line:
                clarification_question = line
                break

    fail_safe_reason = ""
    if selected_next == "FAIL_SAFE":
        fail_safe_reason = text[:400]

    route_reason = text[:1200]
    return RouteDecision(
        next=selected_next,
        route_reason=route_reason,
        task_for_worker="",
        clarification_question=clarification_question,
        fail_safe_reason=fail_safe_reason,
        final_response="",
    )


def _invoke_structured_json(
    model: ChatOpenAI,
    schema: type[StructuredModelT],
    messages: list[BaseMessage],
) -> StructuredModelT:
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False, indent=2)
    response = model.invoke(
        [
            *messages,
            HumanMessage(
                content=(
                    "Return only valid JSON that matches this schema exactly.\n"
                    f"{schema_json}"
                )
            ),
        ]
    )
    raw_text = str(response.content)
    try:
        json_text = _extract_json_text(raw_text)
        data = json.loads(json_text)
        return schema.model_validate(data)
    except Exception:
        if schema is RouteDecision:
            return _coerce_route_decision_from_text(raw_text)  # type: ignore[return-value]
        raise


def generate_report_tool(
    config: DemoConfig,
    agent_name: str,
    task: str,
    analysis: dict[str, Any],
    retrieved_chunks: list[RetrievedChunk],
) -> ReportOutput:
    cited_source_ids = analysis.get("cited_sources", [])
    chunk_map = {chunk["source_id"]: chunk for chunk in retrieved_chunks}
    source_lines = []
    for source_id in cited_source_ids:
        chunk = chunk_map.get(source_id)
        if not chunk:
            continue
        excerpt = chunk["content"].replace("\n", " ")
        if len(excerpt) > 180:
            excerpt = f"{excerpt[:177]}..."
        source_lines.append(
            f"- `{source_id}` {chunk['title']}: {excerpt}"
        )
    if not source_lines:
        source_lines.append("- No KB citation matched the returned source identifiers.")

    evidence_items = analysis.get("evidence", analysis.get("winning_basis", []))
    evidence_text = "\n".join(f"- {item}" for item in evidence_items) if evidence_items else "- None"
    report_markdown = (
        f"# {agent_name} report\n\n"
        f"## Task\n{task}\n\n"
        f"## Conclusion\n"
        f"- Summary: {analysis.get('summary', analysis.get('final_decision', ''))}\n"
        f"- Position: {analysis.get('position', analysis.get('decision_status', ''))}\n"
        f"- Risk/Status: {analysis.get('risk_level', analysis.get('decision_status', ''))}\n"
        f"- Confidence: {analysis.get('confidence', 0)}\n\n"
        f"## Evidence\n"
        + evidence_text
        + "\n\n## Sources\n"
        + "\n".join(source_lines)
    )
    file_path = _write_markdown_report(config, agent_name, task, report_markdown)
    return {
        "agent_name": agent_name,
        "report_markdown": report_markdown,
        "cited_sources": cited_source_ids,
        "file_path": file_path,
    }


def compliance_check_tool(
    config: DemoConfig,
    agent_name: str,
    task: str,
    analysis: dict[str, Any],
    cited_sources: list[str],
) -> ComplianceCheckOutput:
    checklist: list[dict[str, str]] = []
    overall_status = "pass"

    if "risk_level" in analysis:
        risk_level = str(analysis.get("risk_level", "low"))
        if risk_level == "critical":
            overall_status = "fail"
        elif risk_level == "high":
            overall_status = "manual_review"
        elif risk_level == "medium":
            overall_status = "conditional"

        checklist.append(
            {
                "item": "Risk level review",
                "status": overall_status,
                "detail": analysis.get("summary", "No summary provided."),
                "source": ", ".join(cited_sources) or "None",
            }
        )
        checklist.append(
            {
                "item": "Execution position",
                "status": "manual_review" if analysis.get("needs_arbitration") else "pass",
                "detail": analysis.get("position", "No position provided."),
                "source": ", ".join(cited_sources) or "None",
            }
        )
        if analysis.get("requires_human_review"):
            overall_status = "manual_review" if overall_status != "fail" else overall_status
            checklist.append(
                {
                    "item": "Human review requirement",
                    "status": "manual_review",
                    "detail": "The subgraph flagged this case for manual review.",
                    "source": ", ".join(cited_sources) or "None",
                }
            )
    else:
        decision_status = str(analysis.get("decision_status", "UNRESOLVED"))
        if decision_status == "RESOLVED":
            overall_status = "conditional"
        elif decision_status == "UNRESOLVED":
            overall_status = "manual_review"
        else:
            overall_status = "fail"
        checklist.append(
            {
                "item": "Conflict resolution status",
                "status": overall_status,
                "detail": analysis.get("final_decision", "No final decision provided."),
                "source": ", ".join(cited_sources) or "None",
            }
        )
        missing_info = analysis.get("missing_information", [])
        if missing_info:
            checklist.append(
                {
                    "item": "Missing information",
                    "status": "manual_review",
                    "detail": "; ".join(str(item) for item in missing_info),
                    "source": ", ".join(cited_sources) or "None",
                }
            )

    checklist_markdown = "\n".join(
        f"- [{item['status']}] {item['item']}: {item['detail']} (source: {item['source']})"
        for item in checklist
    ) or "- [manual_review] No compliance checklist items generated."
    markdown = (
        f"# {agent_name} compliance checklist\n\n"
        f"## Task\n{task}\n\n"
        f"## Overall Status\n- {overall_status}\n\n"
        f"## Checklist\n{checklist_markdown}\n"
    )
    file_path = _write_markdown_report(config, f"{agent_name}-checklist", task, markdown)
    return {
        "agent_name": agent_name,
        "overall_status": overall_status,
        "checklist": checklist,
        "report_markdown": markdown,
        "file_path": file_path,
    }


def build_contract_risk_subgraph(
    app_config: DemoConfig,
    fallback_model: ChatOpenAI,
    memory_store: LocalMemoryStore,
):
    model = _build_subgraph_model(
        model_name=app_config.contract_model_name,
        base_url=app_config.contract_base_url,
        fallback_model=fallback_model,
        api_key=app_config.contract_api_key or app_config.supervisor_api_key,
    )
    def retrieve_contract_context(
        state: DomainSubgraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = _extract_thread_id(config)
        kb_context, retrieved_chunks = _retrieve_relevant_chunks(
            domain_name="contract_risk",
            query=state["task"],
            kb_url=app_config.contract_kb_url,
            memory_store=memory_store,
            thread_id=thread_id,
        )
        return {
            "kb_context": kb_context,
            "retrieved_chunks": retrieved_chunks,
        }

    def generate_contract_opinion(
        state: DomainSubgraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = _extract_thread_id(config)
        summary_row = memory_store.latest_session_summary(thread_id) if thread_id else None
        summary_text = str(summary_row["summary"]) if summary_row else ""
        conversation_context = _build_conversation_context(
            state.get("messages", []),
            summary_text,
            app_config.recent_message_window,
        )
        opinion = _invoke_structured_json(
            model=model,
            schema=DomainOpinion,
            messages=[
                SystemMessage(
                    content=(
                        "You are the contract_risk_subgraph for a construction safety demo.\n"
                        "Only analyze contract, legal-liability, payment, settlement, and "
                        "responsibility-allocation issues.\n"
                        "Do not analyze operational site safety unless it materially affects "
                        "contractual responsibility.\n"
                        "If the case also contains operational safety concerns, set "
                        "needs_arbitration=true and recommended_next_agent=arbiter_subgraph.\n"
                        "Use the provided task text and retrieved KB context only.\n"
                        "Populate cited_sources with the source_id values that directly support the answer."
                    )
                ),
                *conversation_context,
                HumanMessage(
                    content=(
                        f"Task:\n{state['task']}\n\n"
                        f"Knowledge base context:\n{state['kb_context']}"
                    )
                ),
            ],
        )
        opinion_dict = opinion.model_dump()
        opinion_dict["agent_name"] = "contract_risk_subgraph"
        report = generate_report_tool(
            config=app_config,
            agent_name="contract_risk_subgraph",
            task=state["task"],
            analysis=opinion_dict,
            retrieved_chunks=state.get("retrieved_chunks", []),
        )
        compliance_check = compliance_check_tool(
            config=app_config,
            agent_name="contract_risk_subgraph",
            task=state["task"],
            analysis=opinion_dict,
            cited_sources=report["cited_sources"],
        )
        return {
            "opinion": opinion_dict,
            "report": report,
            "compliance_check": compliance_check,
            "messages": [
                AIMessage(
                    content=_format_opinion_message(
                        "contract_risk_subgraph",
                        opinion_dict,
                    ),
                    name="contract_risk_subgraph",
                )
            ],
        }

    graph = StateGraph(DomainSubgraphState)
    graph.add_node("retrieve_contract_context", retrieve_contract_context)
    graph.add_node("generate_contract_opinion", generate_contract_opinion)
    graph.add_edge(START, "retrieve_contract_context")
    graph.add_edge("retrieve_contract_context", "generate_contract_opinion")
    graph.add_edge("generate_contract_opinion", END)
    return graph.compile()


def build_safety_plan_subgraph(
    app_config: DemoConfig,
    fallback_model: ChatOpenAI,
    memory_store: LocalMemoryStore,
):
    model = _build_subgraph_model(
        model_name=app_config.safety_model_name,
        base_url=app_config.safety_base_url,
        fallback_model=fallback_model,
        api_key=app_config.safety_api_key or app_config.supervisor_api_key,
    )
    def retrieve_safety_context(
        state: DomainSubgraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = _extract_thread_id(config)
        kb_context, retrieved_chunks = _retrieve_relevant_chunks(
            domain_name="safety_plan",
            query=state["task"],
            kb_url=app_config.safety_kb_url,
            memory_store=memory_store,
            thread_id=thread_id,
        )
        return {
            "kb_context": kb_context,
            "retrieved_chunks": retrieved_chunks,
        }

    def generate_safety_opinion(
        state: DomainSubgraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = _extract_thread_id(config)
        summary_row = memory_store.latest_session_summary(thread_id) if thread_id else None
        summary_text = str(summary_row["summary"]) if summary_row else ""
        conversation_context = _build_conversation_context(
            state.get("messages", []),
            summary_text,
            app_config.recent_message_window,
        )
        opinion = _invoke_structured_json(
            model=model,
            schema=DomainOpinion,
            messages=[
                SystemMessage(
                    content=(
                        "You are the safety_plan_subgraph for a construction safety demo.\n"
                        "Only analyze construction method, hazard control, work permits, "
                        "pre-task controls, and operational safety risks.\n"
                        "Do not make legal or payment judgments except when they directly "
                        "block safe execution.\n"
                        "If the case also contains contract or responsibility conflicts, set "
                        "needs_arbitration=true and recommended_next_agent=arbiter_subgraph.\n"
                        "Use the provided task text and retrieved KB context only.\n"
                        "Populate cited_sources with the source_id values that directly support the answer."
                    )
                ),
                *conversation_context,
                HumanMessage(
                    content=(
                        f"Task:\n{state['task']}\n\n"
                        f"Knowledge base context:\n{state['kb_context']}"
                    )
                ),
            ],
        )
        opinion_dict = opinion.model_dump()
        opinion_dict["agent_name"] = "safety_plan_subgraph"
        report = generate_report_tool(
            config=app_config,
            agent_name="safety_plan_subgraph",
            task=state["task"],
            analysis=opinion_dict,
            retrieved_chunks=state.get("retrieved_chunks", []),
        )
        compliance_check = compliance_check_tool(
            config=app_config,
            agent_name="safety_plan_subgraph",
            task=state["task"],
            analysis=opinion_dict,
            cited_sources=report["cited_sources"],
        )
        return {
            "opinion": opinion_dict,
            "report": report,
            "compliance_check": compliance_check,
            "messages": [
                AIMessage(
                    content=_format_opinion_message(
                        "safety_plan_subgraph",
                        opinion_dict,
                    ),
                    name="safety_plan_subgraph",
                )
            ],
        }

    graph = StateGraph(DomainSubgraphState)
    graph.add_node("retrieve_safety_context", retrieve_safety_context)
    graph.add_node("generate_safety_opinion", generate_safety_opinion)
    graph.add_edge(START, "retrieve_safety_context")
    graph.add_edge("retrieve_safety_context", "generate_safety_opinion")
    graph.add_edge("generate_safety_opinion", END)
    return graph.compile()


def build_arbiter_subgraph(
    app_config: DemoConfig,
    fallback_model: ChatOpenAI,
    memory_store: LocalMemoryStore,
):
    model = _build_subgraph_model(
        model_name=app_config.arbiter_model_name,
        base_url=app_config.arbiter_base_url,
        fallback_model=fallback_model,
        api_key=app_config.arbiter_api_key or app_config.supervisor_api_key,
    )
    def retrieve_arbiter_context(
        state: ArbiterSubgraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = _extract_thread_id(config)
        policy_hint = (
            "Decision policy:\n"
            "- If there is unresolved human-safety risk, prefer the more conservative option.\n"
            "- If contractual responsibility is unclear and affects execution, prefer escalation.\n"
            "- If evidence is insufficient, do not force a decision.\n"
            "- When confidence is low on a high-risk case, escalate to human review."
        )
        kb_context, retrieved_chunks = _retrieve_relevant_chunks(
            domain_name="arbiter",
            query=state["task"],
            kb_url=app_config.arbiter_kb_url,
            memory_store=memory_store,
            thread_id=thread_id,
        )
        return {
            "kb_context": f"{policy_hint}\n\n{kb_context}",
            "retrieved_chunks": retrieved_chunks,
        }

    def resolve_conflict(
        state: ArbiterSubgraphState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = _extract_thread_id(config)
        summary_row = memory_store.latest_session_summary(thread_id) if thread_id else None
        summary_text = str(summary_row["summary"]) if summary_row else ""
        conversation_context = _build_conversation_context(
            state.get("messages", []),
            summary_text,
            app_config.recent_message_window,
        )
        opinions_json = json.dumps(state["opinions"], ensure_ascii=False, indent=2)
        result = _invoke_structured_json(
            model=model,
            schema=ArbiterDecision,
            messages=[
                SystemMessage(
                    content=(
                        "You are the arbiter_subgraph for a construction safety demo.\n"
                        "Your job is not to create new domain findings. Compare structured "
                        "opinions, detect conflicts, and output one of:\n"
                        "- RESOLVED\n"
                        "- UNRESOLVED\n"
                        "- ESCALATE_TO_HUMAN\n"
                        "Use the decision policy and be conservative for high-risk cases.\n"
                        "Populate cited_sources with arbiter KB source_id values or subgraph agent names that support the decision."
                    )
                ),
                *conversation_context,
                HumanMessage(
                    content=(
                        f"Task:\n{state['task']}\n\n"
                        f"Decision policy and arbiter KB context:\n{state['kb_context']}\n\n"
                        f"Structured opinions:\n{opinions_json}"
                    )
                ),
            ],
        )
        result_dict = result.model_dump()
        report = generate_report_tool(
            config=app_config,
            agent_name="arbiter_subgraph",
            task=state["task"],
            analysis=result_dict,
            retrieved_chunks=state.get("retrieved_chunks", []),
        )
        compliance_check = compliance_check_tool(
            config=app_config,
            agent_name="arbiter_subgraph",
            task=state["task"],
            analysis=result_dict,
            cited_sources=report["cited_sources"],
        )
        return {
            "arbiter_result": result_dict,
            "report": report,
            "compliance_check": compliance_check,
            "messages": [
                AIMessage(
                    content=_format_arbiter_message(result_dict),
                    name="arbiter_subgraph",
                )
            ],
        }

    graph = StateGraph(ArbiterSubgraphState)
    graph.add_node("retrieve_arbiter_context", retrieve_arbiter_context)
    graph.add_node("resolve_conflict", resolve_conflict)
    graph.add_edge(START, "retrieve_arbiter_context")
    graph.add_edge("retrieve_arbiter_context", "resolve_conflict")
    graph.add_edge("resolve_conflict", END)
    return graph.compile()


class PersistentMultiAgentRuntime:
    def __init__(
        self,
        config: DemoConfig,
        app: Any,
        supervisor_model: ChatOpenAI,
        memory_store: LocalMemoryStore,
    ) -> None:
        self.config = config
        self.app = app
        self.supervisor_model = supervisor_model
        self.memory_store = memory_store

    def _thread_config(self, thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}}

    def create_thread(self) -> str:
        thread_id = uuid.uuid4().hex
        self.memory_store.ensure_thread(thread_id)
        return thread_id

    def list_sessions(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.memory_store.list_sessions(limit=limit)

    def has_thread(self, thread_id: str) -> bool:
        return self.memory_store.thread_exists(thread_id)

    def forget_thread(self, thread_id: str) -> None:
        self.memory_store.forget_thread(thread_id)

    def reset_thread(self, thread_id: str) -> None:
        self.forget_thread(thread_id)
        self.memory_store.ensure_thread(thread_id)

    def _safe_get_state(self, thread_id: str) -> Any | None:
        try:
            return self.app.get_state(self._thread_config(thread_id))
        except Exception:
            return None

    def _maybe_compress_short_term_memory(self, thread_id: str) -> None:
        snapshot = self._safe_get_state(thread_id)
        if snapshot is None:
            return
        messages = list(snapshot.values.get("messages", []))
        non_summary_messages = [m for m in messages if not _is_session_summary_message(m)]
        if len(non_summary_messages) <= self.config.summary_message_threshold:
            return

        existing_summary_row = self.memory_store.latest_session_summary(thread_id)
        existing_summary = str(existing_summary_row["summary"]) if existing_summary_row else ""
        keep_count = self.config.recent_message_window
        messages_to_keep = non_summary_messages[-keep_count:]
        messages_to_compress = non_summary_messages[:-keep_count]
        if not messages_to_compress:
            return

        summary = _summarize_session_memory(
            self.supervisor_model,
            existing_summary,
            messages_to_compress,
        )
        self.memory_store.save_session_summary(
            thread_id=thread_id,
            summary=summary,
            message_count=len(non_summary_messages),
        )

        removals = [RemoveMessage(id=message.id) for message in messages if message.id]
        update_messages: list[BaseMessage] = removals + [
            SystemMessage(content=f"Session summary:\n{summary}")
        ]
        update_messages.extend(messages_to_keep)
        self.app.update_state(
            self._thread_config(thread_id),
            {"messages": update_messages},
        )

    def _store_process_summary(self, thread_id: str) -> None:
        snapshot = self._safe_get_state(thread_id)
        if snapshot is None:
            return
        state_values = snapshot.values
        if not (
            state_values.get("opinions")
            or state_values.get("reports")
            or state_values.get("arbiter_result")
        ):
            return
        summary = _summarize_process_memory(self.supervisor_model, state_values)
        checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
        self.memory_store.save_process_summary(
            thread_id=thread_id,
            summary=summary,
            checkpoint_id=checkpoint_id,
        )

    def invoke_user_message(self, thread_id: str, user_request: str) -> dict[str, Any]:
        self.memory_store.ensure_thread(thread_id)
        config = self._thread_config(thread_id)
        result = self.app.invoke({"messages": [HumanMessage(content=user_request)]}, config=config)
        self.memory_store.touch_thread(thread_id)
        self._maybe_compress_short_term_memory(thread_id)
        self._store_process_summary(thread_id)
        return result


def build_agent_runtime(config: DemoConfig | None = None) -> PersistentMultiAgentRuntime:
    app_config = config or DemoConfig()
    checkpointer = SQLiteCheckpointSaver(app_config.checkpoint_db_path)
    memory_store = LocalMemoryStore(app_config, checkpointer)
    memory_store.ensure_kb_index()
    supervisor_model = _build_chat_model(
        model_name=app_config.supervisor_model_name,
        base_url=app_config.supervisor_base_url,
        api_key=app_config.supervisor_api_key,
    )
    contract_subgraph = build_contract_risk_subgraph(app_config, supervisor_model, memory_store)
    safety_subgraph = build_safety_plan_subgraph(app_config, supervisor_model, memory_store)
    arbiter_subgraph = build_arbiter_subgraph(app_config, supervisor_model, memory_store)

    def build_final_response(state: SupervisorState) -> tuple[str, str]:
        source_list = _aggregated_source_list(state)
        cited_sources_text = "\n".join(f"- {item}" for item in source_list) if source_list else "- None"
        try:
            response = supervisor_model.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a neutral supervisor producing a formal review report. "
                            "Do not add new domain analysis or unsupported claims. "
                            "Use only the provided structured outputs and subgraph reports. "
                            "Return markdown with these exact sections in order:\n"
                            "# Final Review Report\n"
                            "## Workflow Summary\n"
                            "## Subgraph Report Abstracts\n"
                            "## Consolidated Findings\n"
                            "## Cited Sources\n"
                            "## Recommended Next Step\n"
                            "In 'Subgraph Report Abstracts', give one short paragraph per subgraph. "
                            "In 'Cited Sources', list only sources present in the provided materials."
                        )
                    ),
                    HumanMessage(
                        content=(
                            "Synthesize the current structured outputs into the formal report.\n\n"
                            "Structured state:\n"
                            f"{_supervisor_summary_payload(state)}\n\n"
                            "Subgraph reports:\n"
                            f"{_reports_digest(state)}\n\n"
                            "Aggregated cited sources:\n"
                            f"{cited_sources_text}"
                        )
                    ),
                ]
            )
            final_markdown = str(response.content)
            if not _is_complete_final_report(final_markdown):
                final_markdown = _deterministic_final_report(state)
        except Exception:
            final_markdown = _deterministic_final_report(state)
        final_path = _write_markdown_report(
            config=app_config,
            prefix="final-review-report",
            task=_latest_user_message(state.get("messages", [])) or "final-review",
            content=final_markdown,
        )
        return final_markdown, final_path

    def supervisor_node(
        state: SupervisorState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        opinions = state.get("opinions", [])
        arbiter_result = state.get("arbiter_result")

        if arbiter_result:
            final_response, final_report_path = build_final_response(state)
            return {
                "next": "FINISH",
                "final_response": final_response,
                "final_report_path": final_report_path,
                "messages": [AIMessage(content=final_response, name="supervisor")],
            }

        if len(opinions) >= 2:
            handoff_task = (
                "Compare the existing domain opinions, resolve conflicts if possible, "
                "and produce a conservative decision policy output."
            )
            return {
                "next": "arbiter_subgraph",
                "task_for_worker": handoff_task,
                "route_reason": "Multiple domain opinions collected; hand off to arbiter.",
            }

        if len(opinions) == 1:
            opinion = opinions[0]
            if opinion.get("requires_human_review"):
                final_state = {
                    **state,
                    "arbiter_result": {
                        "conflict_detected": False,
                        "decision_status": "ESCALATE_TO_HUMAN",
                        "final_decision": "Manual review required by the first responding subgraph.",
                        "rationale": opinion.get("summary", ""),
                        "winning_basis": opinion.get("evidence", []),
                        "missing_information": [],
                        "safe_fallback": "Escalate this case for manual review before any decision.",
                        "confidence": opinion.get("confidence", 0),
                    },
                }
                final_response, final_report_path = build_final_response(final_state)
                return {
                    "next": "FINISH",
                    "final_response": final_response,
                    "final_report_path": final_report_path,
                    "messages": [
                        AIMessage(
                            content=final_response,
                            name="supervisor",
                        )
                    ],
                    "arbiter_result": final_state["arbiter_result"],
                }

            if opinion.get("recommended_next_agent") == "arbiter_subgraph":
                return {
                    "next": "arbiter_subgraph",
                    "task_for_worker": opinion.get(
                        "handoff_task",
                        "Review the single opinion and determine whether arbitration or escalation is required.",
                    ),
                    "route_reason": "Single opinion explicitly requested arbitration.",
                }

            final_response, final_report_path = build_final_response(state)
            return {
                "next": "FINISH",
                "final_response": final_response,
                "final_report_path": final_report_path,
                "messages": [AIMessage(content=final_response, name="supervisor")],
            }

        latest_user_request = _latest_user_message(state.get("messages", []))
        thread_id = _extract_thread_id(config)
        summary_row = memory_store.latest_session_summary(thread_id) if thread_id else None
        summary_text = str(summary_row["summary"]) if summary_row else ""
        conversation_context = _build_conversation_context(
            state.get("messages", []),
            summary_text,
            app_config.recent_message_window,
        )
        decision = _invoke_structured_json(
            model=supervisor_model,
            schema=RouteDecision,
            messages=[
                SystemMessage(
                    content=(
                        "You are the supervisor for a construction safety multi-agent demo.\n"
                        "You do orchestration only. Do not perform domain analysis.\n"
                        "Available subgraphs:\n"
                        "- contract_risk_subgraph: contract clauses, legal liability, payment and settlement risk.\n"
                        "- safety_plan_subgraph: work method, hazards, controls, permits, execution risk.\n"
                        "- arbiter_subgraph: resolves conflicts between existing domain opinions.\n"
                        "When routing fails, you must use one of these explicit fallback modes:\n"
                        "1. NEED_CLARIFICATION: ask one short clarifying question.\n"
                        "2. MULTI_CAST: dispatch the same case to both contract_risk_subgraph and safety_plan_subgraph.\n"
                        "3. FAIL_SAFE: stop automatic routing and recommend safe manual handling.\n"
                        "Use MULTI_CAST when the input clearly spans both contract risk and operational safety.\n"
                        "Use FAIL_SAFE when routing would be unsafe or unreliable even after considering clarification."
                    )
                ),
                *conversation_context,
                HumanMessage(content=latest_user_request),
            ],
        )

        update = {
            "next": decision.next,
            "task_for_worker": decision.task_for_worker,
            "route_reason": decision.route_reason,
            "clarification_question": decision.clarification_question,
            "fail_safe_reason": decision.fail_safe_reason,
        }
        if decision.next == "FINISH":
            update["final_response"] = decision.final_response
            update["messages"] = [
                AIMessage(content=decision.final_response, name="supervisor")
            ]
        return update

    def contract_node(state: SupervisorState) -> dict[str, Any]:
        result = contract_subgraph.invoke(
            {
                "messages": state.get("messages", []),
                "task": state.get("task_for_worker", "")
                or _latest_user_message(state.get("messages", [])),
            }
        )
        return {
            "messages": result["messages"][-1:],
            "opinions": [result["opinion"]],
            "reports": [result["report"]],
            "compliance_checks": [result["compliance_check"]],
        }

    def safety_node(state: SupervisorState) -> dict[str, Any]:
        result = safety_subgraph.invoke(
            {
                "messages": state.get("messages", []),
                "task": state.get("task_for_worker", "")
                or _latest_user_message(state.get("messages", [])),
            }
        )
        return {
            "messages": result["messages"][-1:],
            "opinions": [result["opinion"]],
            "reports": [result["report"]],
            "compliance_checks": [result["compliance_check"]],
        }

    def multicast_node(state: SupervisorState) -> dict[str, Any]:
        task = state.get("task_for_worker", "") or _latest_user_message(
            state.get("messages", [])
        )
        contract_result = contract_subgraph.invoke(
            {
                "messages": state.get("messages", []),
                "task": task,
            }
        )
        safety_result = safety_subgraph.invoke(
            {
                "messages": state.get("messages", []),
                "task": task,
            }
        )
        return {
            "messages": contract_result["messages"][-1:] + safety_result["messages"][-1:],
            "opinions": [
                contract_result["opinion"],
                safety_result["opinion"],
            ],
            "reports": [
                contract_result["report"],
                safety_result["report"],
            ],
            "compliance_checks": [
                contract_result["compliance_check"],
                safety_result["compliance_check"],
            ],
        }

    def arbiter_node(state: SupervisorState) -> dict[str, Any]:
        result = arbiter_subgraph.invoke(
            {
                "messages": state.get("messages", []),
                "task": state.get("task_for_worker", "")
                or "Resolve the collected domain opinions.",
                "opinions": state.get("opinions", []),
            }
        )
        return {
            "messages": result["messages"][-1:],
            "arbiter_result": result["arbiter_result"],
            "reports": [result["report"]],
            "compliance_checks": [result["compliance_check"]],
        }

    def clarification_node(state: SupervisorState) -> dict[str, Any]:
        question = state.get("clarification_question") or (
            "Please clarify whether you want contract-risk review, safety-plan review, or both."
        )
        return {
            "messages": [
                AIMessage(
                    content=f"Need clarification before routing:\n{question}",
                    name="supervisor",
                )
            ]
        }

    def fail_safe_node(state: SupervisorState) -> dict[str, Any]:
        reason = state.get("fail_safe_reason") or "Automatic routing was not safe enough."
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Fail-safe triggered.\n"
                        f"reason: {reason}\n"
                        "action: escalate to manual review or provide a narrower input."
                    ),
                    name="supervisor",
                )
            ]
        }

    graph = StateGraph(SupervisorState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("contract_risk_subgraph", contract_node)
    graph.add_node("safety_plan_subgraph", safety_node)
    graph.add_node("arbiter_subgraph", arbiter_node)
    graph.add_node("MULTI_CAST", multicast_node)
    graph.add_node("NEED_CLARIFICATION", clarification_node)
    graph.add_node("FAIL_SAFE", fail_safe_node)

    graph.add_edge(START, "supervisor")
    graph.add_edge("contract_risk_subgraph", "supervisor")
    graph.add_edge("safety_plan_subgraph", "supervisor")
    graph.add_edge("arbiter_subgraph", "supervisor")
    graph.add_edge("MULTI_CAST", "supervisor")
    graph.add_edge("NEED_CLARIFICATION", END)
    graph.add_edge("FAIL_SAFE", END)
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "contract_risk_subgraph": "contract_risk_subgraph",
            "safety_plan_subgraph": "safety_plan_subgraph",
            "arbiter_subgraph": "arbiter_subgraph",
            "MULTI_CAST": "MULTI_CAST",
            "NEED_CLARIFICATION": "NEED_CLARIFICATION",
            "FAIL_SAFE": "FAIL_SAFE",
            "FINISH": END,
        },
    )

    app = graph.compile(checkpointer=checkpointer)
    return PersistentMultiAgentRuntime(
        config=app_config,
        app=app,
        supervisor_model=supervisor_model,
        memory_store=memory_store,
    )


def build_multi_agent_app(config: DemoConfig | None = None):
    return build_agent_runtime(config).app


def _latest_assistant_message(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return str(message.content)
    return ""


def _print_sessions(runtime: PersistentMultiAgentRuntime) -> None:
    sessions = runtime.list_sessions()
    if not sessions:
        print("No saved sessions.\n")
        return
    print("Saved sessions:")
    for row in sessions:
        print(
            f"- {row['thread_id']} | updated: {row['updated_at']} | status: {row['status']}"
        )
    print("")


def _select_starting_thread(runtime: PersistentMultiAgentRuntime) -> str:
    sessions = runtime.list_sessions(limit=10)
    if sessions:
        print("Recent sessions:")
        for row in sessions:
            print(f"- {row['thread_id']} (updated {row['updated_at']})")
        print("")
    choice = input("Enter thread_id to resume, or press Enter to create a new session: ").strip()
    if choice:
        if runtime.has_thread(choice):
            return choice
        print("Thread not found. Creating a new session instead.\n")
    return runtime.create_thread()


if __name__ == "__main__":
    runtime = build_agent_runtime()
    current_thread_id = _select_starting_thread(runtime)

    print("Construction safety multi-agent demo")
    print(f"Active thread_id: {current_thread_id}")
    print(
        "Enter a question or case description. Commands: "
        "/exit, /new, /resume <thread_id>, /sessions, /forget <thread_id>, /reset.\n"
    )

    while True:
        try:
            user_request = input("You> ").strip()
        except KeyboardInterrupt:
            print("\nSession interrupted by user. Exiting.")
            break

        if not user_request:
            continue
        if user_request.lower() in {"/exit", "exit", "quit"}:
            break
        if user_request.lower() == "/reset":
            runtime.reset_thread(current_thread_id)
            print(f"Current session reset: {current_thread_id}\n")
            continue
        if user_request.lower() == "/new":
            current_thread_id = runtime.create_thread()
            print(f"New session created: {current_thread_id}\n")
            continue
        if user_request.lower() == "/sessions":
            _print_sessions(runtime)
            continue
        if user_request.lower().startswith("/resume "):
            target = user_request.split(maxsplit=1)[1].strip()
            if runtime.has_thread(target):
                current_thread_id = target
                print(f"Resumed session: {current_thread_id}\n")
            else:
                print(f"Thread not found: {target}\n")
            continue
        if user_request.lower().startswith("/forget "):
            target = user_request.split(maxsplit=1)[1].strip()
            if runtime.has_thread(target):
                runtime.forget_thread(target)
                print(f"Forgot session: {target}\n")
                if target == current_thread_id:
                    current_thread_id = runtime.create_thread()
                    print(f"Switched to new session: {current_thread_id}\n")
            else:
                print(f"Thread not found: {target}\n")
            continue

        result = runtime.invoke_user_message(current_thread_id, user_request)
        final_reply = _latest_assistant_message(result["messages"])
        final_report_path = result.get("final_report_path")
        if final_report_path:
            print(f"\nAssistant>\n{final_reply}\n\nMarkdown saved to:\n{final_report_path}\n")
        else:
            print(f"\nAssistant>\n{final_reply}\n")
