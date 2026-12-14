from langchain_google_genai import ChatGoogleGenerativeAI
from labs.lab07_langchain.lab import label_chain

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
chain = label_chain(model)
print(chain.invoke({"message": "Lovely stay, thank you"}))
