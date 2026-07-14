from pydantic_ai import Agent
from pydantic import BaseModel
from dotenv import load_dotenv


load_dotenv()

class GreetingResult(BaseModel):
    greeting: str
    mood_suggession: str
    emoji: str


# Now create the agent
agent = Agent(
        'google:gemini-flash-lite-latest',
        output_type = GreetingResult,
        instructions = "Be concise, reply with one sentence."
)

# now call the agent 
result = agent.run_sync('My name is abhishek , and i am learning ai')
print(result.output)

