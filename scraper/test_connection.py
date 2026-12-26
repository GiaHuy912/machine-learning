
import urllib.request

url = "http://ufcstats.com/statistics/events/completed?page=all"

try:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0"
        }
    )

    response = urllib.request.urlopen(request, timeout=20)

    html = response.read().decode(
        "utf-8",
        errors="ignore"
    )

    print("STATUS:", response.status)
    print("URL CUOI:", response.url)
    print("DO DAI HTML:", len(html))

    print("\n========== NOI DUNG HTML ==========")
    print(html[:3000])

except Exception as e:
    print("LOI:", e)
