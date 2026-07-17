import gradio as gr
from huggingface_hub import InferenceClient
import os
import json
import random

from prompts import PROMPTS

with open("data/quizzes.json", "r") as f:
    quiz_questions = json.load(f)

with open("data/brain_facts.json", "r") as f:
    brain_facts = json.load(f)

categories = sorted(set(fact["category"] for fact in brain_facts))

with open("data/flashcards.json", "r") as f:
    flashcards = json.load(f)

with open("data/summaries.json", "r") as f:
    summaries = json.load(f)

summary_topics = [
    item["topic"]
    for item in summaries
]

with open("data/memory_tricks.json", "r") as f:
    memory_tricks = json.load(f)

memory_concepts = [
    item["concept"]
    for item in memory_tricks
]
    
if not os.path.exists("embeddings/neuro_knowledge.pkl"):

    print("Creating NeuroLink embeddings...")

    os.makedirs("embeddings", exist_ok=True)

    import create_embeddings

    print("Embedding creation complete!")

else:

    print("NeuroLink embeddings already exist!")


from retrieval import retrieve_information

client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")


css = """
/* ============================= */
/* NeuroBridge AI Theme */
/* ============================= */



.gradio-container {

    --deepOcean: #061D35;
    --oceanBlue: #095A86;
    --cyanGlow: #15ACC9;
    --softGray: #DDE2E1;
    --white: #FFFFFF;


    background:

        radial-gradient(
            circle at 15% 85%,
            rgba(21,172,201,0.55),
            transparent 35%
        ),

        radial-gradient(
            circle at 85% 25%,
            rgba(9,90,134,0.85),
            transparent 45%
        ),

        linear-gradient(
            135deg,
            #061D35,
            #095A86
        );


    min-height:100vh;

    font-family:
        "Inter",
        "Segoe UI",
        sans-serif;

}



/* ============================= */
/* Title + Description */
/* ============================= */



h1 {

    color: #FFFFFF !important;

    font-size: 42px !important;

    font-weight: 800 !important;

    text-align: center !important;

    letter-spacing: 1px;


    text-shadow:

        0 0 15px rgba(21,172,201,0.8),

        0 0 35px rgba(21,172,201,0.4);

}



/* ============================= */
/* Chat Description */
/* ============================= */


.subtitle {

    color:#FFFFF !important;

    font-size:18px;

    font-weight:500;

    text-align:center;

    opacity:0.9;




}


/* ============================= */
/* Chat Messages */
/* ============================= */


.message {

    border-radius:

        18px !important;


    padding:

        12px 16px !important;

}



/* User Messages */


.message.user {

    background:

        linear-gradient(
            135deg,
            #15ACC9,
            #095A86
        ) !important;


    color:black !important;


}








/* AI Messages */


.message.bot {

    background:

        rgba(221,226,225,0.15)

        !important;


    color:white !important;


    border:

        1px solid

        rgba(221,226,225,0.25);

}



/* ============================= */
/* Text Input */
/* ============================= */


textarea {


    background:

        rgba(255,255,255,0.12)

        !important;


    backdrop-filter:

        blur(15px);


    border:

        1px solid

        rgba(161,201,209,0.5)

        !important;


    border-radius:

        22px !important;


    color:white !important;

}



textarea::placeholder {

    color:

        rgba(255,255,255,0.65);











}



textarea:focus {


    border-color:

        #15ACC9 !important;


    box-shadow:

        0 0 15px

        rgba(21,172,201,0.5);

}



/* ============================= */
/* Buttons */
/* ============================= */


button {


    background:

        rgba(21,172,201,0.25)

        !important;


    color:white !important;


    border:

        1px solid

        rgba(161,201,209,0.4)

        !important;


    border-radius:

        20px !important;


    transition:

        0.25s ease;

}



button:hover {


    background:

        rgba(21,172,201,0.55)

        !important;


    transform:

        translateY(-2px);


    box-shadow:

        0 0 18px

        rgba(21,172,201,0.45);




}



/* ============================= */
/* Dropdown (SAFE VERSION) */
/* ============================= */


/*.gr-dropdown {

    background:
        rgba(255,255,255,0.12) !important;

    border:
        1px solid
        rgba(161,201,209,0.5) !important;

    border-radius:
        18px !important;








}


.gr-dropdown label {

    color:white !important;

    font-weight:700;

}*/



label {


    color:white !important;

    font-weight:700;

}



/* ============================= */
/* Example Buttons */
/* ============================= */


#starter-buttons button {


    border-radius:

        25px !important;





    padding:

        10px 18px;


    font-size:

        14px;

}



#starter-buttons button:hover {


    box-shadow:

        0 0 18px

        rgba(21,172,201,0.6);

}



/* ============================= */
/* Scrollbar */
/* ============================= */


::-webkit-scrollbar {

    width:8px;







}



::-webkit-scrollbar-thumb {


    background:

        #15ACC9;


    border-radius:

        10px;

}

/* ============================= */
/* Navigation Tabs */
/* ============================= */


.tab-nav {

    display:flex !important;

    justify-content:center;

    gap:20px;

    margin-top:25px;

    margin-bottom:30px;



}



.tab-nav button {


    background:

        rgba(255,255,255,0.12) !important;


    color:white !important;


    border:

        1px solid

        rgba(161,201,209,0.4)

        !important;


    border-radius:

        20px !important;


    padding:

        12px 28px !important;


    font-size:

        15px !important;


    font-weight:

        700 !important;


    transition:

        .25s ease;



}



.tab-nav button:hover {


    background:

        rgba(21,172,201,0.45)

        !important;


    transform:

        translateY(-3px);



}



/* Active Tab */


.tab-nav button.selected {


    background:



        linear-gradient(

            135deg,

            #15ACC9,

            #095A86

        ) !important;


    box-shadow:

        0 0 18px

        rgba(21,172,201,.5);






}

"""


current_style = "Standard"
#quiz
current_quiz = []
quiz_index = 0
score = 0
#flashcard
flashcard_index = 0
current_flashcards = []

def start_quiz():

    global current_quiz
    global quiz_index
    global score

    score = 0

    current_quiz = random.sample(
        quiz_questions,
        10
    )

    quiz_index = 0

    q = current_quiz[quiz_index]

    return (
        f"## Question 1/10\n\n{q['question']}",

        gr.update(
            choices=q["options"],
            value=None,
            visible=True
        ),

        "",

        gr.update(
            visible=False
        ),  # hide results

        gr.update(
            visible=False
        ),  # hide start quiz button

        gr.update(
            visible=True
        ),  # show submit button

        gr.update(
            visible=True
        ),  # show next button

        gr.update(
            visible=False
        ),  # hide start another quiz

        gr.update(
            visible=False
        )   # hide ask chatbot
    )

def check_answer(choice):

    global score

    q = current_quiz[quiz_index]

    if choice == q["answer"]:

        score += 1

        return (
            "✅ Correct!\n\n" +
            q["explanation"]
        )

    else:

        return (
            f"❌ Incorrect.\n\n"
            f"Correct answer: **{q['answer']}**\n\n"
            f"{q['explanation']}"
        )


def next_question():

    global quiz_index

    quiz_index += 1


    if quiz_index >= len(current_quiz):

        return (

            "",  # clear question

            gr.update(
                visible=False
            ),  # hide answer choices

            "",  # clear feedback

            gr.update(
                value=f"""
# 🎉 NeuroLink Assessment Complete!

## 🧠 Your Score: {score}/{len(current_quiz)}

You answered **{round((score/len(current_quiz))*100)}%** of questions correctly.

---

Great work exploring neuroscience!

Keep strengthening your understanding by reviewing concepts, asking NeuroLink questions, or trying another assessment.

🧠 *Every question helps build a stronger understanding of the brain.*
""",
                visible=True
            ),  # show results


            gr.update(
                visible=False
            ),  # hide next button

            gr.update(
                visible=False
            ),  # hide submit answer button


            gr.update(
                visible=True
            ),  # show start another quiz button


            gr.update(
                visible=True
            )   # show ask chatbot button

        )


    q = current_quiz[quiz_index]


    return (

        f"## Question {quiz_index + 1}/{len(current_quiz)}\n\n{q['question']}",

        gr.update(
            choices=q["options"],
            value=None
        ),

        "",

        gr.update(
            visible=False
        ),  # hide results

        gr.update(
            visible=True
        ),  # show next button

        gr.update(
            visible=True
        ),  # show submit button

        gr.update(
            visible=False
        ),  # hide start another quiz

        gr.update(
            visible=False
        )   # hide ask chatbot

    )



    return (

        f"## Question {quiz_index + 1}/{len(current_quiz)}\n\n{q['question']}",

        gr.update(
            choices=q["options"],
            value=None
        ),

        "",

        gr.update(
            value="",
            visible=False
        ),

        gr.update(
            visible=True
        )

    )

def show_flashcard():

    global current_flashcards
    global flashcard_index

    current_flashcards = flashcards
    flashcard_index = 0

    card = current_flashcards[flashcard_index]

    return (
        f"## 🧠 {card['term']}",
        "Click Reveal Answer to see the definition!",
        gr.update(visible=True),
        gr.update(visible=True),
        gr.update(visible=True)
    )


def reveal_flashcard():

    card = current_flashcards[flashcard_index]

    return (
        f"## 🧠 {card['term']}",
        card["definition"],
        gr.update(visible=True),
        gr.update(visible=True),
        gr.update(visible=True)
    )

def next_flashcard():

    global flashcard_index

    flashcard_index += 1

    if flashcard_index >= len(current_flashcards):
        flashcard_index = 0

    card = current_flashcards[flashcard_index]

    return (
        f"## 🧠 {card['term']}",
        "Click Reveal Answer to see the definition!",
        gr.update(visible=True),
        gr.update(visible=True),
        gr.update(visible=True)
    )


def previous_flashcard():

    global flashcard_index

    flashcard_index -= 1

    if flashcard_index < 0:
        flashcard_index = len(current_flashcards) - 1

    card = current_flashcards[flashcard_index]

    return (
        f"## 🧠 {card['term']}",
        "Click Reveal Answer to see the definition!",
        gr.update(visible=True),
        gr.update(visible=True),
        gr.update(visible=True)
    )
    
def update_style(choice):
    global current_style
    current_style = choice
    print("Learning mode changed to:", current_style)

def go_to_chat():
    return gr.Tabs(selected=0)

    ask_button.click(
    go_to_chat,
    outputs=tabs
)

def random_fact(category):

    matching_facts = [
        fact["fact"]
        for fact in brain_facts
        if fact["category"] == category
    ]

    return random.choice(matching_facts)

def show_memory_trick(concept):

    for item in memory_tricks:

        if item["concept"] == concept:

            return item["trick"]

    return "Memory trick not found."

def breakdown_concept_ai(concept, level):

    prompt = f"""
Explain the neuroscience concept: {concept}

Audience level:
{level}

Make the explanation clear, accurate, and educational.
Include:
- definition
- how it works
- why it matters
- a simple analogy if helpful
"""

    try:

        response = client.chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=700,
            temperature=0.4
        )

        return response.choices[0].message.content


    except Exception as e:

        print("Breakdown Error:", e)

        return "Unable to generate explanation right now."

def respond(message, history):

    relevant_info = retrieve_information(message)

    system_prompt = PROMPTS[current_style]

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": f"""
Use this neuroscience information if helpful:

{relevant_info}

Question:

{message}
"""
        }
    ]

    try:

        response = client.chat_completion(
            messages=messages,
            max_tokens=800,
            temperature=0.3
        )

        answer = response.choices[0].message.content

        if answer is None:
            return "Sorry, I couldn't generate a response right now."

        return answer


    except Exception as e:
        print("API Error:", e)
        return "🧠 NeuroLink is temporarily unavailable. Please try again later."


def show_summary(topic):

    for item in summaries:

        if item["topic"] == topic:

            return item["summary"]

    return "Summary not found."

def show_study_tool(tool):

    return (
        gr.update(
            visible=(tool == "flashcards")
        ),

        gr.update(
            visible=(tool == "summaries")
        ),

        gr.update(
            visible=(tool == "memory")
        ),

        gr.update(
            visible=(tool == "concepts")
        )
    )
    
with gr.Blocks() as demo:
    gr.Markdown(
    """
    # 🧠 NeuroLink
    
    <p class="subtitle">
    Your interactive neuroscience learning assistant.
    </p>
    """
    )
    with gr.Tabs() as tabs:

        # TAB 1: CHATBOT
        with gr.Tab("🧠 Chat Tutor", id=0):

            style = gr.Dropdown(
                choices=[
                    "Simple",
                    "Standard",
                    "Gen Z",
                    "Deep Dive"
                ],
                value="Standard",
                label="Learning Mode"
            )


            style.change(
                fn=update_style,
                inputs=style,
                outputs=[]
            )


            chatbot = gr.ChatInterface(
                fn=respond,

                examples=[
                    "🧠 Explain neuroplasticity",
                    "⚡ How do neurons send signals?",
                    "💾 How does memory form?",
                    "🧬 How do genes influence the brain?"
                ],

                cache_examples=False
            )


        with gr.Tab("📝 Quiz Mode", id=1):

            gr.Markdown(
                """
                # 🧠 NeuroLink Assessment
                Test your neuroscience knowledge.
                """
            )


            quiz_question = gr.Markdown(
                "Press Start Quiz to begin!"
            )


            quiz_answers = gr.Radio(
                choices=[],
                label="Answer Choices"
            )


            feedback = gr.Markdown()

            results = gr.Markdown(
                visible=False
            )

            start_button = gr.Button(
                "🚀 Start Quiz",
            )


            submit_button = gr.Button(
                "Submit Answer",
                visible=False
            )


            next_button = gr.Button(
                "Next Question →",
                visible=False
            )
            
            start_button2 = gr.Button(
                "🚀 Start Another Quiz",
                visible=False
)


            ask_button = gr.Button(
                "🧠 Ask NeuroLink",
                visible=False
)

            start_button.click(
                start_quiz,
                outputs=[
                    quiz_question,
                    quiz_answers,
                    feedback,
                    results,
                    start_button,
                    submit_button,
                    next_button,
                    start_button2,
                    ask_button
                ]
            )

            start_button2.click(
                start_quiz,
                outputs=[
                    quiz_question,
                    quiz_answers,
                    feedback,
                    results,
                    start_button,
                    submit_button,
                    next_button,
                    start_button2,
                    ask_button
                ]
            )

            submit_button.click(
                check_answer,
                inputs=quiz_answers,
                outputs=feedback
            )

            next_button.click(
                next_question,
                outputs=[
                    quiz_question,
                    quiz_answers,
                    feedback,
                    results,
                    next_button,
                    submit_button,
                    start_button2,
                    ask_button
                ]
            )

            ask_button.click(
                go_to_chat,
                outputs=tabs
            )


        with gr.Tab("🌎 Brain Facts", id=2):


            gr.Markdown(
                """
                # 🌎 Brain Explorer
                Discover fascinating facts about the human brain.
                Did you know? Your brain is constantly changing based on your experiences.
                ---
                """
            )


            with gr.Row():

                fact_category = gr.Dropdown(
                    choices=categories,
                    value=categories[0],
                    label="Explore Category"
            )


            fact_button = gr.Button(
                "🧠 Surprise Me"
            )


            fact_output = gr.Markdown(
                """
                Click the button to uncover a brain fact!
                """
            )

            fact_button.click(
                fn=random_fact,
                inputs=fact_category,
                outputs=fact_output
)


        with gr.Tab("📚 Study Tools"):

            gr.Markdown(
                """
                # 📚 NeuroStudy Hub
                
                Interactive tools to help you master neuroscience.
                """
            )


            with gr.Row():

                flashcards_button = gr.Button(
                    "🗂 Flashcards"
                )

                summaries_button = gr.Button(
                    "📝 Summaries"
                )

                memory_button = gr.Button(
                    "🧠 Memory Tricks"
                )

                concepts_button = gr.Button(
                    "🔬 Concept Breakdown"
                )


            with gr.Column(
                visible=False
            ) as flashcard_section:

                gr.Markdown(
                    "## 🗂 Flashcards"
                )


                flashcard_term = gr.Markdown(
                    "Press Start Flashcards to begin!"
                )


                flashcard_definition = gr.Markdown()


                start_flashcards = gr.Button(
                    "🚀 Start Flashcards"
                )
                
                with gr.Row():

                    previous_card = gr.Button(
                        "⬅ Previous",
                        visible=False
                    )

                    reveal_card = gr.Button(
                        "👀 Reveal Answer",
                        visible=False
                    )

                    next_card = gr.Button(
                        "Next ➡",
                        visible=False
                    )

            with gr.Column(
                visible=False
            ) as summary_section:

                gr.Markdown(
                    "## 📝 Summaries"
                )


                summary_dropdown = gr.Dropdown(
                    choices=summary_topics,
                    label="Select Topic"
                )


                summary_output = gr.Markdown(
                    "Choose a topic to view a summary!"
                )


                summary_dropdown.change(
                    show_summary,
                    inputs=summary_dropdown,
                    outputs=summary_output
                )

            with gr.Column(
                visible=False
            ) as memory_section:

                gr.Markdown(
                    "## 🧠 Memory Tricks"
                )


                memory_dropdown = gr.Dropdown(
                    choices=memory_concepts,
                    label="Choose a Concept"
                )


                memory_output = gr.Markdown(
                    "Select a concept to reveal a memory trick!"
                )


                memory_dropdown.change(
                    show_memory_trick,
                    inputs=memory_dropdown,
                    outputs=memory_output
                )

            with gr.Column(
                visible=False
            ) as concept_section:

                gr.Markdown(
                    "## 🔬 Concept Breakdown"
                )


                breakdown_concept = gr.Textbox(
                    label="Enter a neuroscience concept",
                    placeholder="Example: Alzheimer's disease, neurons, synapses..."
                )


                breakdown_level = gr.Dropdown(
                    choices=[
                        "Beginner",
                        "AP Student",
                        "College Neuroscience"
                    ],
                    value="AP Student",
                    label="Learning Level"
                )


                breakdown_button = gr.Button(
                    "🧠 Explain Concept"
                )


                breakdown_output = gr.Markdown()


                breakdown_button.click(
                    breakdown_concept_ai,
                    inputs=[
                        breakdown_concept,
                        breakdown_level
                    ],
                    outputs=breakdown_output
                )
                
            flashcards_button.click(
                lambda: show_study_tool("flashcards"),
                outputs=[
                    flashcard_section,
                    summary_section,
                    memory_section,
                    concept_section
                ]
            )

            summaries_button.click(
                lambda: show_study_tool("summaries"),
                outputs=[
                    flashcard_section,
                    summary_section,
                    memory_section,
                    concept_section
                ]
            )

            memory_button.click(
                lambda: show_study_tool("memory"),
                outputs=[
                    flashcard_section,
                    summary_section,
                    memory_section,
                    concept_section
                ]
            )

            concepts_button.click(
                lambda: show_study_tool("concepts"),
                outputs=[
                    flashcard_section,
                    summary_section,
                    memory_section,
                    concept_section
                ]
            )

    start_flashcards.click(
        show_flashcard,
        outputs=[
            flashcard_term,
            flashcard_definition,
            previous_card,
            reveal_card,
            next_card
        ]
    )

    reveal_card.click(
        reveal_flashcard,
        outputs=[
            flashcard_term,
            flashcard_definition,
            previous_card,
            reveal_card,
            next_card
        ]
    )

    next_card.click(
        next_flashcard,
        outputs=[
            flashcard_term,
            flashcard_definition,
            previous_card,
            reveal_card,
            next_card
        ]
    )

    previous_card.click(
        previous_flashcard,
        outputs=[
            flashcard_term,
            flashcard_definition,
            previous_card,
            reveal_card,
            next_card
        ]
    )

demo.launch(css=css)