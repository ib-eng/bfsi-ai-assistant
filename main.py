from similarity import get_similar_response
from guardrails import is_unsafe
from transformers import pipeline

# Load small language model (lightweight)
generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

def generate_llm_response(query):
    prompt = (
        "Respond professionally to the banking query without generating financial numbers.\n"
        f"Query: {query}\nResponse:"
    )

    result = generator(
    prompt,
    max_new_tokens=80,
    temperature=0.7,
    do_sample=True
)


    generated_text = result[0]["generated_text"]

    # Remove prompt from output
    clean_output = generated_text[len(prompt):].strip()

    return clean_output


def main():
    while True:
        query = input("\nAsk your query (type 'exit' to quit): ")

        if query.lower() == "exit":
            print("Exiting assistant...")
            break

        # Guardrail check
        if is_unsafe(query):
            print("⚠ I'm unable to assist with that request. Please contact official support.")
            continue

        # Similarity layer
        dataset_response = get_similar_response(query)

        if dataset_response:
            print("\n✅ Dataset Response:")
            print(dataset_response)
        else:
            print("\n🤖 LLM Response:")
            llm_response = generate_llm_response(query)
            print(llm_response)


if __name__ == "__main__":
    main()