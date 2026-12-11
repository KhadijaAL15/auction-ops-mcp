"""Quick check: start the server over stdio like Claude Desktop does and call every tool."""
import asyncio, json, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("TOOLS:", [t.name for t in tools.tools])
            for name, args in [("get_auction_kpis", {}),
                               ("get_auction_kpis", {"group_by": "make"}),
                               ("analyze_unsold_reasons", {}),
                               ("find_unsold_vehicles", {"min_rounds": 3, "limit": 3}),
                               ("get_vehicle", {"vehicle_id": "V100007"})]:
                res = await s.call_tool(name, args)
                print(f"\n== {name} {args}\n", res.content[0].text[:700])
            res = await s.read_resource("auction://data-dictionary")
            print("\nRESOURCE ok:", res.contents[0].text[:60])

asyncio.run(main())
