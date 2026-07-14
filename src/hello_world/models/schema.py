from pydantic import BaseModel, Field




class WeatherInfo(BaseModel):
    """Structure weather metric return to the user"""
    temperature: str = Field("the local temp in celcius")
    condition: str = Field("clear , foggy sunny rainy weather condition")
    city: str = Field("The name of the location the weather of")


class AssistantResponse(BaseModel):
    """The Unified multi tool response schema emitted by the agent"""
    summary: str = Field("The conversation text summary resolving the query")
    weather: WeatherInfo | None = Field(default=None , description="Populated if weather data")
    needs_more_info: bool = Field(default=False, description="True if parameters were missing or vague.")
