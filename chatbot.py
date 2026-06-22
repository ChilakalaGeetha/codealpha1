import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
nltk.download('punkt')
faqs = {
    "What is AI?": "AI stands for Artificial Intelligence, the simulation of human intelligence in machines.",
    "Advantages of using AI?": "AI automates repetitive tasks, reduces human error, accelerates data analysis, and provides 24/7 availability.",
    "What are the types of AI?": "The main types are Narrow AI (specialized tasks), General AI (human-like intelligence), and Super AI (beyond human capability).",
    "What is machine learning?": "Machine learning is a subset of AI where systems learn from data and improve performance without explicit programming.",
    "What is deep learning?": "Deep learning is a branch of machine learning using neural networks with many layers to model complex patterns in data.",
    "What are common applications of AI?": "AI is used in healthcare, finance, autonomous vehicles, natural language processing, robotics, and recommendation systems.",
    "What are the risks of AI?": "Risks include bias in algorithms, job displacement, privacy concerns, and misuse in harmful applications."
}
faq_questions = list(faqs.keys())
vectorizer = TfidfVectorizer().fit(faq_questions)
faq_vectors = vectorizer.transform(faq_questions)          
def get_answer(user_query):
    user_vec = vectorizer.transform([user_query])
    similarities = cosine_similarity(user_vec, faq_vectors)
    best_match = similarities.argmax()
    score = similarities[0][best_match]
    if score < 0.2:  # threshold for weak matches
        return "Sorry, I don't know the answer to that yet."
    return faqs[faq_questions[best_match]]
print("Chatbot: Hi! Ask me something about AI (type 'exit' to quit).")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Chatbot: Goodbye!")
        break
    response = get_answer(user_input)
    print("Chatbot:", response)
