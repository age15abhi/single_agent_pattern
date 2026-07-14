
import os

from dotenv import load_dotenv
import httpx


load_dotenv()



"""
    Here we define the get weather tool
"""
async def fetch_live_weather(city: str) -> str :
    """
        Communicate with the external api to fetch the weather details
    """
    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key:
        return "Api Key not found"
    # Now send the request to the open weather
    async with httpx.AsyncClient() as client:
        try:
 
            # Step 1 : First convert the city in the lat lng using the geocoding api
            geo_url = "http://api.openweathermap.org/geo/1.0/direct"
            geo_res = await client.get(
                geo_url, 
                params={"q": city, "limit": 1, "appid": api_key},
                timeout=5.0
            )

            geo_data = geo_res.json()
            if not geo_data:
                return f"Error: Could not locate a city named '{city}'."
 
            lat = geo_data[0]["lat"]
            lon = geo_data[0]["lon"]

            # Step 2: Query the Weather Endpoint
            weather_url = "https://api.openweathermap.org/data/2.5/weather"
            weather_res = await client.get(
                weather_url,
                params={
                    "lat": lat,
                    "lon": lon,
                    "units": "metric",  # Use 'imperial' for Fahrenheit / mph
                    "lang": "en",
                    "appid": api_key
                },
                timeout=5.0
            )
            if weather_res.status_code == 200:
                return weather_res.text
            else:
                return f"Weather API Error {weather_res.status_code}: {weather_res.text}"

        except httpx.RequestError as exc:
            return f"Network connectivity failure to OpenWeather: {exc}" 









