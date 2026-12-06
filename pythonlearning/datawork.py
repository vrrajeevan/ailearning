from pprint import pprint
import pandas as pd
import requests
import os
from datetime import datetime, timedelta
import matplotlib.pyplot as plt


def get_weather(latitude=28.6139, longitude=77.2090):  # Example coordinates for New Delhi, India
    today = datetime.now()
    last_week_date = today - timedelta(days=7)

    # Format dates
    start_time = last_week_date.strftime('%Y-%m-%d')
    end_time = today.strftime('%Y-%m-%d')

    url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&start_date={start_time}&end_date={end_time}&daily=temperature_2m_max,temperature_2m_min"
    response = requests.get(url)
    data = response.json()
    #pprint(data, indent=4, sort_dicts=False)
    return data["daily"]


daily_temperatures=get_weather()

#Data Frame Creation
df = pd.DataFrame({
    "date": pd.to_datetime(daily_temperatures["time"]),
    "max_temp": daily_temperatures["temperature_2m_max"],
    "min_temp": daily_temperatures["temperature_2m_min"]
})


print(df)

if(not os.path.exists("data")):
    os.makedirs("data")

df.to_csv("data/temperature_data.csv", index=False)

# Plotting
plt.figure(figsize=(10, 5))
plt.plot(df["date"], df["max_temp"], label="Max Temperature", color='r')
plt.plot(df["date"], df["min_temp"], label="Min Temperature", color='b')
plt.title("Daily Max and Min Temperatures for the Last Week")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid()
#plt.savefig("data/temperature_plot.png")