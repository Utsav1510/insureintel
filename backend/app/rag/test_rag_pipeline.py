from backend.app.rag.rag_pipeline import answer_question


if __name__ == "__main__":
    question = "What is this document about?"

    result = answer_question(question)

    print("Question:")
    print(question)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(source)