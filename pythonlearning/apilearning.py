from pprint import pprint

import requests

def get_weather(latitude, longitude):
     complete_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m"
     response = requests.get(complete_url)
     data = response.json()
     print(type(data).__name__)  # Print the type of the response data
     #pprint(data, indent=4, sort_dicts=False)
     print(data["generationtime_ms"])  # Print the entire JSON response                        
     print(data["current"]["temperature_2m"])
    #print(data.dumps(data, indent=4))  # Pretty print the JSON response
    # return response

get_weather(latitude=28.6139, longitude=77.2090)  # Example coordinates for New Delhi, India