import asyncio
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# server.py would build the server as in Lab 14 and end with mcp.run().
params = StdioServerParameters(command="python", args=["server.py"])

async def main():
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            client = genai.Client()
            reply = await client.aio.models.generate_content(
                model="gemini-2.5-flash",
                contents="Refund for SS-2001?",
                config=types.GenerateContentConfig(tools=[session]),
            )
            print(reply.text)

asyncio.run(main())
