
import joblib

# ==================================================
# 1. LOAD TRAINED MODEL
# ==================================================

model = joblib.load("models/best_model.pkl")

print("\n" + "=" * 70)
print("             FAKE NEWS DETECTION SYSTEM")
print("                  FULL NEWS TESTING")
print("=" * 70)


# ==================================================
# 2. FULL-LENGTH NEWS ARTICLES
# ==================================================

news_samples = [

    {
    "title": "Fictional Test: A Secret Device Claims to Generate Unlimited Electricity",
    "text": """
    A fictional company has announced a device that supposedly produces
    unlimited electricity without requiring fuel, sunlight or any other
    energy source. The company claims that the technology could eliminate
    electricity bills worldwide.

    According to an imaginary spokesperson, the device has already been
    tested successfully, although no independent laboratory results have
    been published. The company has also declined to provide technical
    documentation.

    The announcement has attracted attention online, with several
    fictional social media accounts describing it as the greatest
    scientific discovery in history.
    """
},
{
    "title": "Fictional Test: Scientists Claim Ordinary Water Can Replace Every Medicine",
    "text": """
    An imaginary online report claims that drinking ordinary water can
    cure every known disease within a few days. The report attributes
    this claim to unnamed scientists but does not identify any research
    institution or medical study.

    It further claims that hospitals are hiding this discovery from the
    public. No verifiable evidence or recognised medical organisation
    is provided to support the statements.
    """
},
{
    "title": "Fictional Test: A New Smartphone Can Charge Fully in One Second",
    "text": """
    A fictional technology brand claims to have developed a smartphone
    battery that can charge completely in one second and operate for
    several months without charging again.

    The imaginary announcement provides no independent test results,
    technical specifications or verified demonstrations. Nevertheless,
    an invented promotional statement describes the device as a
    revolutionary breakthrough that will make existing chargers
    unnecessary.
    """
},
{
    "title": "Fictional Test: An Imaginary Government Announces Free Money for Everyone",
    "text": """
    A fictional online article claims that every citizen will receive
    a large cash payment automatically from the government starting
    next week.

    The article does not identify an official government notification,
    department or verified announcement. It asks readers to share the
    message widely and claims that anyone who does not share it will
    lose the supposed benefit.

    No official source is cited to support the announcement.
    """
},
{
    "title": "Fictional Test: A Hidden Planet Will Appear in the Sky Tomorrow",
    "text": """
    An imaginary viral post claims that a previously undiscovered planet
    will become visible to everyone without a telescope tomorrow night.
    It says that unnamed astronomers have confirmed the event but does
    not identify any observatory or scientific organisation.

    The post encourages readers to ignore official astronomy websites
    and instead trust its unverified prediction. No observational data
    or scientific evidence is provided.
    """
    }
]


# ==================================================
# 3. PREDICTION FUNCTION
# ==================================================

def predict_news(title, text):

    combined_text = title + " " + text

    prediction = int(model.predict([combined_text])[0])

    score = float(
        model.decision_function([combined_text])[0]
    )

    if prediction == 1:
        result = "FAKE NEWS"
    else:
        result = "REAL NEWS"

    return result, score


# ==================================================
# 4. TEST ALL NEWS ARTICLES
# ==================================================

results = []

for i, news in enumerate(news_samples, start=1):

    title = news["title"]
    article = news["text"]

    result, score = predict_news(title, article)

    print("\n" + "=" * 70)
    print(f"ARTICLE {i}")
    print("=" * 70)

    print("\nHEADLINE:")
    print(title)

    print("\nFULL NEWS:")
    print(article.strip())

    print("\nMODEL PREDICTION:", result)

    print("DECISION SCORE:", round(score, 4))

    print("-" * 70)

    results.append({
        "Article Number": i,
        "Headline": title,
        "Prediction": result,
        "Decision Score": round(score, 4)
    })


# ==================================================
# 5. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("                  FINAL TEST SUMMARY")
print("=" * 70)

for item in results:

    print(
        f"Article {item['Article Number']}: "
        f"{item['Prediction']} | "
        f"Score: {item['Decision Score']}"
    )

real_count = sum(
    1 for item in results
    if item["Prediction"] == "REAL NEWS"
)

fake_count = sum(
    1 for item in results
    if item["Prediction"] == "FAKE NEWS"
)

print("\nTOTAL ARTICLES:", len(results))
print("REAL NEWS PREDICTIONS:", real_count)
print("FAKE NEWS PREDICTIONS:", fake_count)

print("\nTesting completed successfully!")
print("=" * 70)
