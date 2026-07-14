# src/hello_world/main.py
import asyncio
from dotenv import load_dotenv

# from hello_world.agents import weather_agent


async def main():
    load_dotenv()


    print("🚀 Triggering Weather Pipeline...")
    user_query = "What's the weather in Tokyo and what's 25 * 4?"
    response = await weather_agent.run_sync(user_query)
    print(response.data.model_dump_json(indent=2))

if __name__ == "__main__":
    asyncio.run(main())

