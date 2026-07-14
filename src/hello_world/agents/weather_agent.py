from pydantic_ai import Agent, RunContext
from dotenv import load_dotenv

from hello_world.models.schema import AssistantResponse
from hello_world.tools.calculate_tool import evaluate_math_expression
from hello_world.tools.get_weather_tool import fetch_live_weather


load_dotenv()


async def get_weather_tool(ctx: RunContext, city: str) -> str:
    """
    Get current weather for a specific city location.
    
    Args:
        city: The name of the city target to search for (e.g., 'Tokyo', 'London').
    """
    return await fetch_live_weather(city)

def calculate_tool(ctx: RunContext, expression: str) -> str:
    """
    Safely calculates basic arithmetic math expression strings.
    
    Supported operators include addition (+), subtraction (-), multiplication (*), 
    division (/), and exponents (**).
    
    Args:
        expression: The mathematical string expression to evaluate (e.g., '25 * 4 + 10').
    """
    # Simply delegates context-free calculations directly to our safe engine
    return evaluate_math_expression(expression)



# Now create the weather_agent
weather_agent = Agent(
        'google:gemini-flash-lite-latest',
        output_type = AssistantResponse,
        instructions = "You are a helpful assistant that checks the weather and calculates math expressions.",
)

# Define the tools
weather_agent.tool(get_weather_tool)
weather_agent.tool(calculate_tool)


if __name__ == "__main__":
    result = weather_agent.run_sync("What's the weather in jaipur Rajasthan and what's 25 * 4?")
    print(result.output)
