from dataclasses import dataclass

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext
from dotenv import load_dotenv



# Here create the context schema
@dataclass
class DatabaseDeps:
    """ Dependencies inject into agent"""
    user_id: str
    database_connection: dict[str , str]



# first define the query result 
class QueryResult(BaseModel):
    sql_query: str
    explaination: str
    is_safe: bool

load_dotenv()

# Create the deps 
deps = DatabaseDeps(
        user_id='abhishek123',
        database_connection={"name" : "ecommerce_db"}
        )

# Now create the agent
agent = Agent(
        'google:gemini-flash-lite-latest',
        output_type = QueryResult,
        instructions = "You are a SQL expert. Generate safe SELECT queries only.",
)

# Now we can use the deps as the context in each function or the decorator
# like tools and the system decorator
def add_context(ctx: RunContext[DatabaseDeps]) -> str:
    return f"""
    User ID: {ctx.deps.user_id}
    Available tables: users, orders, products
    Database: {ctx.deps.database_connection['name']}
    IMPORTANT: Only generate SELECT queries for safety.
    """

# now call the Agent
# Deps are send at the runtime
result = agent.run_sync('Show me all order from the last month', deps= deps)
print(result.output.sql_query)

