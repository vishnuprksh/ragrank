(basic-evaluation)=
# Basic Evaluation

To perform the basic evaluation, you need to configure an LLM provider. 

**Please choose ONE of the following options based on your preference.**

```{admonition} Attention
:class: Tip

We use these LLMs for internal evaluation metrics. You must set both the API key and the model name for your chosen provider, otherwise you will encounter an error 🤓.
```

### Option 1: Using OpenAI

If you are using OpenAI, set your API key (which you can create at [platform.openai.com/api-keys](https://platform.openai.com/api-keys)) and the model name in your terminal:

```bash
export OPENAI_API_KEY="<your_openai_api_key>"
export OPENAI_MODEL="gpt-4o"
```

You can find the list of available OpenAI models at [platform.openai.com/docs/models](https://platform.openai.com/docs/models).

### Option 2: Using OpenRouter

If you prefer OpenRouter, set the API key (which you can create at [openrouter.ai/keys](https://openrouter.ai/keys)) and the model name in your terminal:

```bash
export OPENROUTER_API_KEY="<your_openrouter_api_key>"
export OPENROUTER_MODEL="meta-llama/llama-3-8b-instruct:free"
```

You can find the list of available OpenRouter models at [openrouter.ai/models](https://openrouter.ai/models).

---

### Verify Configuration

Before running your evaluation, you can verify that your LLM configuration is set up correctly by running the following command in your terminal:

```bash
ragrank test-config
```

This will check your environment variables and ensure the LLM can be initialized correctly.

---

### Run Evaluation

To perform the evaluation, you can create a `main.py` file and run it directly from your terminal:

```bash
cat <<EOF > main.py
from ragrank import evaluate
from ragrank.dataset import from_dict
from ragrank.metric import response_relevancy

# Define your dataset
data = from_dict({
    "question": "What is the capital of France?",
    "context": ["France is famous for its iconic landmarks such as the Eiffel Tower and its rich culinary tradition."],
    "response": "The capital of France is Paris.",
})

# Evaluate the response relevance metric
result = evaluate(data, metrics=[response_relevancy])

# Display the evaluation results
print(result.to_dataframe())
EOF

python main.py
```

By setting the environment variables, Ragrank automatically picks up the right model and provider.

Congratulations 🎉, you have done your first step. 
> A journey of thousand miles starts with the first step 🌱.


Now you can deep dive into the [core concepts 🔥](../core_concepts/index.md) of RAG evaluation.