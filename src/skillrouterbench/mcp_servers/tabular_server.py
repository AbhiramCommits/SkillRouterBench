"""MCP server for invented monthly inquiry figures (data/metrics.csv). The benchmark does not use it."""

import csv
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("TabularServer", log_level="WARNING")
METRICS = Path("data/metrics.csv")


@mcp.tool()
def query_metrics(product: str = "", region: str = "", quarter: str = "") -> str:
    """Total inquiry volume and mean response hours, filtered by product, region and quarter."""
    wanted = {"product": product, "region": region, "quarter": quarter}
    with METRICS.open() as f:
        rows = [r for r in csv.DictReader(f) if all(not v or r[k].lower() == v.lower() for k, v in wanted.items())]
    if not rows:
        return json.dumps({"rows": 0})
    hours = [float(r["median_response_hours"]) for r in rows]
    return json.dumps({"rows": len(rows), "inquiry_volume": sum(int(r["inquiry_volume"]) for r in rows),
                       "mean_response_hours": round(sum(hours) / len(hours), 2)})


if __name__ == "__main__":
    mcp.run()
