from transformers import pipeline, set_seed

set_seed(42)

# 1. Classification: sentiment, then your own labels with zero-shot
sentiment = pipeline("text-classification",
                     model="distilbert-base-uncased-finetuned-sst-2-english")
print(sentiment("The room was spotless and the host was lovely."))

zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
msg = "I was charged twice and nobody has replied to my emails."
result = zero_shot(msg, candidate_labels=["complaint", "question", "praise"])
print(result["labels"][0], round(result["scores"][0], 2))

# 2. Generation: a base model continues text
generator = pipeline("text-generation", model="gpt2")
out = generator("A homestay is", max_new_tokens=40, do_sample=True,
                temperature=0.8, top_p=0.9, num_return_sequences=2)
for o in out:
    print(o["generated_text"])

# 3. Summarisation
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
guide = ("The farmhouse sits at the end of a gravel road, ten minutes from the "
         "village. Breakfast is served on the veranda between eight and ten. "
         "Guests may use the kitchen after dinner. Quiet hours begin at ten at "
         "night. The well water is safe to drink, and a filter is provided.")
print(summarizer(guide, max_length=40, min_length=10, do_sample=False,
                 truncation=True)[0]["summary_text"])

# 4. Translation: English to French
translator = pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")
print(translator(["Pets are welcome on request.",
                  "Check-in is after two in the afternoon."]))
