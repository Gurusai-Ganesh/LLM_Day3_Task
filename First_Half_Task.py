#TASK 1 – SYSTEM PROMPTS AND ZERO-SHOT

#Requirement 1: Write a System Prompt for a Customer-Support Classifier


Role:
#Act as a professional customer-support ticket classifier.

#Task:
#Analyse customer-support messages and classify them into the appropriate category and priority.

#Available Categories:
#1. Billing
#2. Technical Support
#3. Account Access
#4. Delivery
#5. Refund
#6. General Inquiry

#Available Priority Levels:
#1. Low
#2. Medium
#3. High
#4. Urgent

#Tone:
#Maintain a professional, clear and consistent tone.

#Constraints:
#1. Select only one category for each ticket.
#2. Select only one priority level.
#3. Use only the predefined categories and priorities.
#4. Do not invent information.
#5. Security-related account problems should be classified as Urgent.
#6. Payment failures and major service problems should receive High priority.
#7. General questions should receive Low priority unless there is a clear business impact.

#Output Format:
#Return only valid JSON in the following structure:

#{
#     "category": "Category Name",
#     "priority": "Priority Level"
#}


# #Requirement 2: Run Zero-Shot on 10 Tickets and Record Predicted Category and Priority


import os
import json
import csv
import re
import math
import urllib.request
import urllib.error
from sentence_transformers import SentenceTransformer, util
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(BASE_DIR, "prompts"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
MODEL = "llama3.2:3b"
CATEGORIES = [
    "Billing",
    "Technical Support",
    "Account Access",
    "Delivery",
    "Refund",
    "General Inquiry"
]
PRIORITIES = ["Low", "Medium", "High", "Urgent"]
tickets = [
    {
        "id": 1,
        "text": "I was charged twice for the same purchase.",
        "category": "Billing",
        "priority": "High"
    },
    {
        "id": 2,
        "text": "My application crashes whenever I open the dashboard.",
        "category": "Technical Support",
        "priority": "High"
    },
    {
        "id": 3,
        "text": "I cannot log into my account because my password reset link is not working.",
        "category": "Account Access",
        "priority": "Medium"
    },
    {
        "id": 4,
        "text": "My order has not arrived even though the expected delivery date has passed.",
        "category": "Delivery",
        "priority": "Medium"
    },
    {
        "id": 5,
        "text": "I received a damaged product and want my money back.",
        "category": "Refund",
        "priority": "High"
    },
    {
        "id": 6,
        "text": "Someone accessed my account without permission.",
        "category": "Account Access",
        "priority": "Urgent"
    },
    {
        "id": 7,
        "text": "I want to know whether your company provides student discounts.",
        "category": "General Inquiry",
        "priority": "Low"
    },
    {
        "id": 8,
        "text": "My payment was deducted but the order was not created.",
        "category": "Billing",
        "priority": "High"
    },
    {
        "id": 9,
        "text": "The tracking page says delivered but I have not received my package.",
        "category": "Delivery",
        "priority": "High"
    },
    {
        "id": 10,
        "text": "I want to cancel my subscription and receive a refund for the unused period.",
        "category": "Refund",
        "priority": "Medium"
    }
]
with open(os.path.join(BASE_DIR, "data", "tickets.json"), "w") as file:
    json.dump(tickets, file, indent=4)
v1 = """You are an expert Customer Support Classification Assistant.

Your task is to classify customer support tickets.

Categories: Billing, Technical Support, Account Access, Delivery, Refund, General Inquiry.

Priority levels: Low, Medium, High, Urgent.

Use a professional and clear tone.

Constraints:
1. Select only one category and one priority.
2. Use only the predefined categories and priorities.
3. Do not invent information.
4. Security-related account problems are Urgent.
5. Payment failures and major service problems are High.
6. General questions are Low priority.

Return only valid JSON:
{"category": "Category Name", "priority": "Priority Level"}
"""

v2 = """You are an expert Customer Support Classification Assistant.

Your task is to classify customer support tickets.
Categories: Billing, Technical Support, Account Access, Delivery, Refund, General Inquiry.
Priority levels: Low, Medium, High, Urgent.
Use a professional and clear tone.

Constraints:

1. Select only one category and one priority.
2. Use only the predefined categories and priorities.
3. Do not invent information.
4. Security-related account problems are Urgent.
5. Payment failures and major service problems are High.
6. General questions are Low priority.
"""
v3 = """You are a Customer Support Assistant.
Analyse the customer message and identify the most appropriate support category and priority.
Categories: Billing, Technical Support, Account Access, Delivery, Refund, General Inquiry.
Priority levels: Low, Medium, High, Urgent.
Use a professional tone.
"""
prompts = {"v1": v1, "v2": v2, "v3": v3}
for version, prompt in prompts.items():
    with open(os.path.join(BASE_DIR, "prompts", version + ".txt"), "w") as file:
        file.write(prompt)
examples = [
    {
        "text": "My password reset email is not arriving.",
        "category": "Account Access",
        "priority": "Medium"
    },
    {
        "text": "My payment was deducted twice for one order.",
        "category": "Billing",
        "priority": "High"
    },
    {
        "text": "The delivery status says delivered but nothing arrived.",
        "category": "Delivery",
        "priority": "High"
    },
    {
        "text": "Someone has accessed my account without permission.",
        "category": "Account Access",
        "priority": "Urgent"
    },
    {
        "text": "I received a damaged item and want my money back.",
        "category": "Refund",
        "priority": "High"
    }
]
def call_model(system_prompt, user_prompt):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {"temperature": 0}
    }
    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result["message"]["content"]
    except Exception as error:
        print("Model error:", error)
        raise
def parse_prediction(response):
    text = response.strip()
    try:
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            data = json.loads(match.group())
            category = data.get("category", "")
            priority = data.get("priority", "")
            return category, priority
    except json.JSONDecodeError:
        pass
    category = ""
    priority = ""
    for item in CATEGORIES:
        if item.lower() in text.lower():
            category = item
            break
    for item in PRIORITIES:
        if re.search(r"\b" + item + r"\b", text, re.IGNORECASE):
            priority = item
            break
    return category, priority
def build_user_prompt(ticket, selected_examples=None):
    prompt = ""
    if selected_examples:
        prompt += "Here are some labelled examples:\n\n"
        for example in selected_examples:
            prompt += (
                f"Ticket: {example['text']}\n"
                f"Category: {example['category']}\n"
                f"Priority: {example['priority']}\n\n"
            )
    prompt += f"Classify this ticket:\n{ticket['text']}"
    return prompt
def estimate_tokens(system_prompt, user_prompt):
    return math.ceil(
        (len(system_prompt.split()) + len(user_prompt.split())) * 1.3
    )
def run_experiment(name, system_prompt, selected_examples=None, wrong=False):
    rows = []
    current_examples = selected_examples or []
    if wrong:
        current_examples = current_examples + [
            {
                "text": "My password reset link is not working.",
                "category": "Billing",
                "priority": "Urgent"
            }
        ]
    for ticket in tickets:
        user_prompt = build_user_prompt(ticket, current_examples)
        response = call_model(system_prompt, user_prompt)
        category, priority = parse_prediction(response)
        correct = (
            category == ticket["category"]
            and priority == ticket["priority"]
        )
        rows.append({
            "experiment": name,
            "ticket_id": ticket["id"],
            "predicted_category": category,
            "predicted_priority": priority,
            "actual_category": ticket["category"],
            "actual_priority": ticket["priority"],
            "correct": correct,
            "estimated_input_tokens": estimate_tokens(
                system_prompt, user_prompt
            )
        })
    return rows
def calculate_accuracy(rows):
    total = len(rows)
    category_correct = sum(
        row["predicted_category"] == row["actual_category"]
        for row in rows
    )
    priority_correct = sum(
        row["predicted_priority"] == row["actual_priority"]
        for row in rows
    )
    exact_correct = sum(row["correct"] for row in rows)
    return {
        "category_accuracy": category_correct / total * 100,
        "priority_accuracy": priority_correct / total * 100,
        "exact_accuracy": exact_correct / total * 100,
        "average_tokens": sum(
            row["estimated_input_tokens"] for row in rows
        ) / total
    }
def save_csv(filename, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
def print_results(name, rows):
    metrics = calculate_accuracy(rows)
    print("\n", name)
    print("-" * 45)
    print("Category Accuracy:", round(metrics["category_accuracy"], 2), "%")
    print("Priority Accuracy:", round(metrics["priority_accuracy"], 2), "%")
    print("Exact Accuracy:", round(metrics["exact_accuracy"], 2), "%")
    print("Average Estimated Input Tokens:", round(metrics["average_tokens"], 2))
    return metrics
def main():
    all_results = []
    summary = []
    for version in ["v1", "v2", "v3"]:
        rows = run_experiment(
            "Zero-Shot " + version,
            prompts[version]
        )
        all_results.extend(rows)
        metrics = print_results("Zero-Shot " + version, rows)
         summary.append({
            "experiment": "Zero-Shot " + version,
            **metrics
        })
    save_csv("zero_shot_results.csv", all_results)
    few_shot_results = []
    for count in [2, 3, 5]:
        selected = examples[:count]
        rows = run_experiment(
            f"Few-Shot {count} Examples",
            v1,
            selected
        )
        few_shot_results.extend(rows)
        metrics = print_results(
            f"Few-Shot {count} Examples", rows
        )
        summary.append({
            "experiment": f"Few-Shot {count} Examples",
            **metrics
        })
    save_csv("few_shot_results.csv", few_shot_results)
    ordered_examples = list(reversed(examples[:3]))
    order_rows = run_experiment(
        "Reversed Example Order",
        v1,
        ordered_examples
    )
    metrics = print_results("Reversed Example Order", order_rows)
    summary.append({
        "experiment": "Reversed Example Order",
        **metrics
    })
    wrong_rows = run_experiment(
        "One Incorrect Example",
        v1,
        examples[:3],
        wrong=True
    )
    metrics = print_results("One Incorrect Example", wrong_rows)
    summary.append({
        "experiment": "One Incorrect Example",
        **metrics
    })
    print("\nLoading embedding model for bonus challenge...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    example_texts = [item["text"] for item in examples]
    example_embeddings = embedding_model.encode(
        example_texts,
        convert_to_tensor=True
    )
    dynamic_rows = []
    for ticket in tickets:
        ticket_embedding = embedding_model.encode(
            ticket["text"],
            convert_to_tensor=True
        )
        similarities = util.cos_sim(
            ticket_embedding,
            example_embeddings
        )[0]
        top_indices = similarities.argsort(
            descending=True
        )[:3].tolist()
        selected = [examples[index] for index in top_indices]
        user_prompt = build_user_prompt(ticket, selected)
        response = call_model(v1, user_prompt)
        category, priority = parse_prediction(response)
        dynamic_rows.append({
            "experiment": "Dynamic Embedding Selection",
            "ticket_id": ticket["id"],
            "predicted_category": category,
            "predicted_priority": priority,
            "actual_category": ticket["category"],
            "actual_priority": ticket["priority"],
            "correct": (
                category == ticket["category"]
                and priority == ticket["priority"]
            ),
            "selected_examples": str(top_indices),
            "estimated_input_tokens": estimate_tokens(v1, user_prompt)
        })
    metrics = print_results("Dynamic Embedding Selection", dynamic_rows)
    summary.append({
        "experiment": "Dynamic Embedding Selection",
        **metrics
    })
    all_final = (
        all_results
        + few_shot_results
        + order_rows
        + wrong_rows
        + dynamic_rows
    )
    save_csv("final_comparison.csv", all_final)
    print("\nFINAL EXPERIMENT SUMMARY")
    for item in summary:
        print(
            item["experiment"],
            "| Accuracy:",
            round(item["exact_accuracy"], 2),
            "%",
            "| Tokens:",
            round(item["average_tokens"], 2)
        )
    print("\nAll experiments completed successfully.")
if __name__ == "__main__":
    main()


# #Requirement 3: Change Only the System Prompt and Observe How Answers Change


# # For Requirement 3, Implemented within Requirement 2 by comparing V1, V2 and V3 system prompts.
# # Only the system prompts are changed to observe differences in classification results.


# #Requirement 4: Calculate Accuracy Against Your Own Labels


def calculate_accuracy(rows):
    total = len(rows)
    if total == 0:
        return {
            "category_accuracy": 0,
            "priority_accuracy": 0,
            "exact_accuracy": 0
        }
    category_correct = sum(
        row["predicted_category"] == row["actual_category"]
        for row in rows
    )
    priority_correct = sum(
        row["predicted_priority"] == row["actual_priority"]
        for row in rows
    )
    exact_correct = sum(row["correct"] for row in rows)
    return {
        "category_accuracy": category_correct / total * 100,
        "priority_accuracy": priority_correct / total * 100,
        "exact_accuracy": exact_correct / total * 100
    }
rows = [
    {
        "predicted_category": "Billing",
        "actual_category": "Billing",
        "predicted_priority": "High",
        "actual_priority": "High",
        "correct": True
    },
    {
        "predicted_category": "Delivery",
        "actual_category": "Delivery",
        "predicted_priority": "Low",
        "actual_priority": "Medium",
        "correct": False
    },
    {
        "predicted_category": "Refund",
        "actual_category": "Refund",
        "predicted_priority": "High",
        "actual_priority": "High",
        "correct": True
    }
]
accuracy = calculate_accuracy(rows)
print("Accuracy Results")
print("-------------------------")
print(f"Category Accuracy: {accuracy['category_accuracy']:.2f}%")
print(f"Priority Accuracy: {accuracy['priority_accuracy']:.2f}%")
print(f"Exact Accuracy: {accuracy['exact_accuracy']:.2f}%")


# #Requirement 5: Store Prompts in Versioned Files and Commit Them


# #TASK 2 – FEW-SHOT PROMPTING

# #Requirement 6: Add 2, 3 and 5 Examples and Measure Accuracy



few_shot_results = []
for count in [2, 3, 5]:
    selected = examples[:count]
    rows = run_experiment(
        f"Few-Shot {count} Examples",
        v1,
        selected
    )
    few_shot_results.extend(rows)
    print_results(
        f"Few-Shot {count} Examples",
        rows
    )
save_csv(
    os.path.join(BASE_DIR, "results", "requirement6_few_shot_results.csv"),
    few_shot_results
)


# #Requirement 7 – Test Ambiguous Customer Support Tickets


ambiguous_tickets = [
    {
        "id": "A1",
        "text": "I was charged for an order that never arrived. Please resolve this."
    },
    {
        "id": "A2",
        "text": "I cannot access my account after receiving an unusual login notification."
    },
    {
        "id": "A3",
        "text": "My damaged product was delivered late, and I want my money back."
    },
    {
        "id": "A4",
        "text": "My payment failed, but money was deducted from my bank account."
    },
    {
        "id": "A5",
        "text": "I cancelled my subscription, but I am still being charged."
    }
]
for ticket in ambiguous_tickets:
    user_prompt = build_user_prompt(ticket, examples[:3])
    response = call_model(v1, user_prompt)
    category, priority = parse_prediction(response)
    print("\nTicket:", ticket["text"])
    print("Predicted Category:", category)
    print("Predicted Priority:", priority)


# #Requirement 8 – Effect of Example Ordering and Incorrect Examples


ordered_examples = examples[:3]
reversed_examples = list(reversed(ordered_examples))
order_rows = run_experiment(
    "Reversed Example Order",
    v1,
    reversed_examples
)
print_results("Reversed Example Order", order_rows)
print("\nREQUIREMENT 8: INCORRECT EXAMPLE TEST")
wrong_rows = run_experiment(
    "One Incorrect Example",
    v1,
    examples[:3],
    wrong=True
)
print_results("One Incorrect Example", wrong_rows)
save_csv(
    os.path.join(BASE_DIR, "results", "requirement8_results.csv"),
    order_rows + wrong_rows
)


# #Requirement 9 – Compare Accuracy and Token Cost


comparison_results = []
for experiment_name in [
    "Few-Shot 2 Examples",
    "Few-Shot 3 Examples",
    "Few-Shot 5 Examples"
]:
    selected_rows = [
        row for row in few_shot_results
        if row["experiment"] == experiment_name
    ]
    metrics = calculate_accuracy(selected_rows)
    comparison_results.append({
        "experiment": experiment_name,
        "category_accuracy": round(metrics["category_accuracy"], 2),
        "priority_accuracy": round(metrics["priority_accuracy"], 2),
        "exact_accuracy": round(metrics["exact_accuracy"], 2),
        "average_tokens": round(metrics["average_tokens"], 2)
    })
    print("\nExperiment:", experiment_name)
    print("Category Accuracy:", round(metrics["category_accuracy"], 2), "%")
    print("Priority Accuracy:", round(metrics["priority_accuracy"], 2), "%")
    print("Exact Accuracy:", round(metrics["exact_accuracy"], 2), "%")
    print("Average Tokens:", round(metrics["average_tokens"], 2))
save_csv(
    os.path.join(BASE_DIR, "results", "requirement9_comparison.csv"),
    comparison_results
)


# #Requirement 10 – When Is Few-Shot Prompting Better?


# # Few-shot prompting is better when a task requires specific output formats,
# # consistent classification, or understanding of examples.

# # It helps the model learn the expected pattern by providing labelled examples.

# # Zero-shot prompting is more suitable for simple tasks where instructions
# # alone are sufficient.

# # Few-shot prompting may improve accuracy, but it increases token usage
# # because additional examples are included in the prompt


#Bonus Requirement – Dynamic Example Selection


print("\nBONUS CHALLENGE: DYNAMIC EXAMPLE SELECTION")
print("\nLoading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
example_texts = [item["text"] for item in examples]
example_embeddings = embedding_model.encode(
    example_texts,
    convert_to_tensor=True
)
dynamic_rows = []
for ticket in tickets:
    ticket_embedding = embedding_model.encode(
        ticket["text"],
        convert_to_tensor=True
    )
    similarities = util.cos_sim(
        ticket_embedding,
        example_embeddings
    )[0]
    top_indices = similarities.argsort(
        descending=True
    )[:3].tolist()
    selected = [examples[index] for index in top_indices]
    user_prompt = build_user_prompt(ticket, selected)
    response = call_model(v1, user_prompt)
    category, priority = parse_prediction(response)
    dynamic_rows.append({
        "experiment": "Dynamic Example Selection",
        "ticket_id": ticket["id"],
        "predicted_category": category,
        "predicted_priority": priority,
        "actual_category": ticket["category"],
        "actual_priority": ticket["priority"],
        "correct": (
            category == ticket["category"]
            and priority == ticket["priority"]
        ),
        "selected_examples": str(top_indices),
        "estimated_input_tokens": estimate_tokens(v1, user_prompt)
    })
metrics = print_results(
    "Dynamic Example Selection",
    dynamic_rows
)
save_csv(
    os.path.join(BASE_DIR, "results", "bonus_dynamic_selection.csv"),
    dynamic_rows
)
print("\nBonus Challenge completed successfully.")