
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator

from pydantic import Field

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from ingestion.embedder import build_vectorstore
from retrieval.facts import FactStore, compute, format_fact_observation
from retrieval.retriever import RetrievalConfig, Retriever


logger = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────

INDEXED_TICKERS: list[str] = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]

# Render supplies PORT automatically.
# Local development defaults to port 8000.
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "8000"))

# Add production hostnames through MCP_ALLOWED_HOSTS.
# Example:
# MCP_ALLOWED_HOSTS=financial-agent-mcp.onrender.com
_DEFAULT_ALLOWED_HOSTS = [
    "localhost",
    "localhost:*",
    "127.0.0.1",
    "127.0.0.1:*",
    "mcp-server",
    "mcp-server:*",
]

ALLOWED_HOSTS: list[str] = list(
    dict.fromkeys(
        _DEFAULT_ALLOWED_HOSTS
        + [
            host.strip()
            for host in os.getenv("MCP_ALLOWED_HOSTS", "").split(",")
            if host.strip()
        ]
    )
)

ALLOWED_ORIGINS = (
    [f"http://{host}" for host in ALLOWED_HOSTS]
    + [f"https://{host}" for host in ALLOWED_HOSTS]
)


# ── Lifespan: load resources once at startup ─────────────────────────────────

@asynccontextmanager
async def _lifespan(server: FastMCP) -> AsyncIterator[dict[str, Any]]:
    """Load ChromaDB, retriever and financial facts once."""

    logger.info("MCP server starting...")
    logger.info("Listening on %s:%s", HOST, PORT)

    vectorstore = build_vectorstore()

    logger.info("ChromaDB vectorstore ready.")

    retriever = Retriever(
        RetrievalConfig.from_env(),
        vectorstore=vectorstore,
    )

    logger.info(
        "Retriever config: %s",
        retriever.config.as_dict(),
    )

    try:
        facts = FactStore()
        logger.info(
            "XBRL fact store ready: %s",
            ", ".join(facts.tickers()),
        )
    except FileNotFoundError as exc:
        facts = None
        logger.warning(
            "XBRL fact store unavailable: %s",
            exc,
        )

    try:
        yield {
            "vectorstore": vectorstore,
            "retriever": retriever,
            "facts": facts,
        }
    finally:
        logger.info("MCP server shutting down.")


# ── FastMCP server ───────────────────────────────────────────────────────────

mcp = FastMCP(
    name="sec_filings_mcp",
    lifespan=_lifespan,
    host=HOST,
    port=PORT,
    instructions=(
        "SEC 10-K filing research server. "
        "Use search_filings for open-ended queries across all companies, "
        "list_available_companies to discover indexed tickers, "
        "compare_companies for side-by-side retrieval of per-company evidence, "
        "lookup_financial_fact for exact tagged financial figures, "
        "and compute_metric for arithmetic on those figures."
    ),
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=ALLOWED_HOSTS,
        allowed_origins=ALLOWED_ORIGINS,
    ),
)


# ── Tool 1: Search SEC filings ────────────────────────────────────────────────

@mcp.tool(
    description=(
        "Search SEC 10-K filings for passages relevant to a natural-language "
        "query. Returns the most relevant text chunks with ticker and chunk "
        "metadata for citation. Use compare_companies for explicit comparisons."
    ),
    annotations={
        "readOnlyHint": True,
        "openWorldHint": False,
    },
)
async def search_filings(
    query: Annotated[
        str,
        Field(
            description=(
                "A natural-language question or topic, e.g. "
                "'Apple revenue fiscal year 2024' or "
                "'cloud segment growth drivers'."
            )
        ),
    ],
    ctx: Context,
) -> str:

    retriever = ctx.request_context.lifespan_context["retriever"]

    await ctx.info(f"Searching filings for: {query!r}")

    chunks = await asyncio.to_thread(
        retriever.retrieve,
        query,
    )

    if not chunks:
        return "No results found."

    lines = []

    for i, chunk in enumerate(chunks, start=1):
        snippet = chunk.text[:500].replace("\n", " ").strip()

        lines.append(
            f"[{i}] ticker={chunk.ticker} "
            f"chunk_idx={chunk.chunk_idx}\n"
            f"    {snippet}"
        )

    return "\n\n".join(lines)


# ── Tool 2: List available companies ─────────────────────────────────────────

@mcp.tool(
    description=(
        "Return the list of company tickers whose 10-K filings are indexed. "
        "Use this to discover valid tickers before comparisons."
    ),
    annotations={
        "readOnlyHint": True,
        "openWorldHint": False,
    },
)
async def list_available_companies(
    ctx: Context,
) -> str:

    await ctx.info("Returning list of indexed companies.")

    return ", ".join(INDEXED_TICKERS)


# ── Tool 3: Compare companies ─────────────────────────────────────────────────

@mcp.tool(
    description=(
        "Retrieve 10-K filing passages for each specified company and return "
        "them together in labelled sections for side-by-side comparison."
    ),
    annotations={
        "readOnlyHint": True,
        "openWorldHint": False,
    },
)
async def compare_companies(
    question: Annotated[
        str,
        Field(
            description=(
                "The comparison question or topic, e.g. "
                "'total revenue fiscal year 2024' or "
                "'cloud segment growth drivers'."
            )
        ),
    ],
    tickers: Annotated[
        str,
        Field(
            description=(
                "Comma-separated ticker symbols, e.g. 'AAPL, MSFT'."
            )
        ),
    ],
    ctx: Context,
) -> str:

    retriever = ctx.request_context.lifespan_context["retriever"]

    ticker_list = [
        ticker.strip().upper()
        for ticker in tickers.split(",")
        if ticker.strip()
    ]

    if not ticker_list:
        return (
            "No tickers provided. "
            "Please supply a comma-separated list such as 'AAPL, MSFT'."
        )

    await ctx.info(
        f"Comparing companies: {ticker_list} "
        f"on topic: {question!r}"
    )

    sections: list[str] = []

    for ticker in ticker_list:

        chunks = await asyncio.to_thread(
            retriever.retrieve,
            question,
            None,
            ticker,
        )

        if not chunks:
            sections.append(
                f"=== {ticker} ===\n"
                "No results found for this ticker."
            )
            continue

        lines = []

        for i, chunk in enumerate(chunks, start=1):
            snippet = chunk.text[:500].replace("\n", " ").strip()

            lines.append(
                f"  [{i}] chunk_idx={chunk.chunk_idx}\n"
                f"      {snippet}"
            )

        sections.append(
            f"=== {ticker} ===\n" + "\n\n".join(lines)
        )

    return "\n\n".join(sections)


# ── Tool 4: Lookup financial facts ────────────────────────────────────────────

@mcp.tool(
    description=(
        "Look up an exact financial figure from company 10-K XBRL data. "
        "Requires ticker and concept. Supports revenue, net income, "
        "operating income, EPS, total assets, cash flow, capital expenditures "
        "and segment figures."
    ),
    annotations={
        "readOnlyHint": True,
        "openWorldHint": False,
    },
)
async def lookup_financial_fact(
    ticker: Annotated[
        str,
        Field(description="Indexed ticker, e.g. AAPL."),
    ],
    concept: Annotated[
        str,
        Field(
            description=(
                "Required financial concept, e.g. total net sales, "
                "diluted EPS or us-gaap:Revenues."
            )
        ),
    ],
    ctx: Context,
    fiscal_year: Annotated[
        int | None,
        Field(description="Fiscal year, e.g. 2025. Unset means most recent."),
    ] = None,
    segment: Annotated[
        str | None,
        Field(description="Optional segment, e.g. iPhone or AWS."),
    ] = None,
) -> str:

    store = ctx.request_context.lifespan_context.get("facts")

    if store is None:
        return (
            "Fact database unavailable on this server. "
            "Use search_filings instead."
        )

    await ctx.info(
        f"Fact lookup: {ticker} {concept!r} "
        f"fy={fiscal_year} segment={segment!r}"
    )

    rows, info = await asyncio.to_thread(
        store.lookup,
        ticker,
        concept,
        fiscal_year,
        segment,
    )

    return format_fact_observation(
        rows,
        info,
        concept,
    )


# ── Tool 5: Compute financial metrics ────────────────────────────────────────

@mcp.tool(
    description=(
        "Perform deterministic arithmetic on financial figures. "
        "Supported operations: difference, sum, ratio, pct_change, "
        "margin_pct and cagr_pct."
    ),
    annotations={
        "readOnlyHint": True,
        "openWorldHint": False,
    },
)
async def compute_metric(
    operation: Annotated[
        str,
        Field(
            description=(
                "difference | sum | ratio | pct_change | "
                "margin_pct | cagr_pct"
            )
        ),
    ],
    a: Annotated[
        float,
        Field(description="First operand."),
    ],
    b: Annotated[
        float,
        Field(description="Second operand."),
    ],
    ctx: Context,
    n: Annotated[
        int | None,
        Field(description="Number of periods, for cagr_pct only."),
    ] = None,
) -> str:

    out = compute(
        operation,
        a,
        b,
        n,
    )

    if "error" in out:
        return f"Error: {out['error']}"

    n_note = f", n={n}" if n else ""

    return (
        f"[1] calc={out['operation']}\n"
        f"    {out['formula']} with "
        f"a={a:,.10g}, b={b:,.10g}"
        f"{n_note} = {out['result']:,.2f}"
    )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s [%(levelname)s] "
            "%(name)s: %(message)s"
        ),
    )

    logger.info("Starting SEC Filings MCP server...")
    logger.info("Host: %s", HOST)
    logger.info("Port: %s", PORT)
    logger.info("Transport: streamable-http")

    mcp.run(
        transport="streamable-http",
    )
