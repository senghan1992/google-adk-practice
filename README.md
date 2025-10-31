## Tool Types in ADK

- Function Tools : Tools created by person, tailored to your specific application's needs.
    - functions/Methods : Defaine standard synchronous functions or methods in your code (e.g. Python dev)
    - Agents-as-Tools: Use another, potentially specialized, agent as a tool for a parent agent
    - Long Running Function Tools: Support for tools that perform asynchronous operations or take significant time to complete

- Built-in Tools : Ready-to-use tools provided by the framework for common tasks. Examples: Google Search, code Execution, Retrieval-Augmented Generation (RAG)

- Third-Party Tools: Integrate tools seamlessly from popular external libraries. Examples: LangChain Tools, CrewAI Tools.

- Built in tools와 custom tools (내가 def 함수로 만들어서 사용하는 tool들)은 한번에 사용이 안된다.

```python
def get_current_time() -> dict:
    """
        Get the current time in the format YYYY-MM-DD HH:MM:SS
    """
    return {
        "current_time" : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

root_agent = Agent (
    name="tool_agent",
    model="gemini-2.0-flash",
    description="Tool agent",
    instruction="""
        You are a helpful assistant that can use the following tools:
        - get_current_time
    """,
    tools=[google_search],
    # tools=[get_current_time],
    # tools=[google_search, get_current_time], # <-- Doesn't work
)
```

## LiteLLM
- LiteLLM을 통해서 google-adk에서도 다른 회사의 api들을 사용할 수 있다.
- LiteLLM의 역할은 다른 api들에 접근하는 규격을 통일해줬다고 보면 된다
- adk에서 중간 단계의 역할을 해주는 역할이며 원래는 google-adk에서만 제공해주는 LLM 모델만 연결이 가능했지만 openrouter, LiteLLM등 중간 단계를 담당해주는 tool들이 많이 나오면서 이제는 google-adk에서도 다른 여러 회사들의 api들을 연동해서 사용할 수 있다.

## Structured Output
- 내가 원하는 형식의 output 형태를 정하고 해당 형식으로 output을 내보내도록 설정할 수 있다.

```python
from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field

class CapitalOutput(BaseModel):
    capital : str = Field(description="The capital of the country.")

structured_capital_agent = LlmAgent(
    # ... name, model, description
    instruction = """
        You are a Capital Information Agent. Given a country, respond ...
    """
    output_schema=CapitalOutput, # Enforce JSON output
    output_key="found_capital" # Store result in state['found_capital']
    # Cannot use tools=[get_capital_city] effectively here
)


class EmailContent(BaseModel):
    subject: str = Field(
        description="The subject line of the email. Should be concise and descriptive."
    )
    body: str = Field(
        description="The main content of the email. Should be well-formatted with proper greeting, paragraphs, and signal"
    )

root_agent = LlmAgent(
    name="email_agent",
    model="gemini-2.0-flash",
    instruction="""
        You are an Email Generation Assistant.
        Your task is to generate a professional email based on the user's request.
        ...
        ...
        IMPORTANT : Your response MUST be valid JSON matching this structure:
        {
            "subject": "Subject line here",
            "body" : "Email body here with proper paragraphs and formatting",
        }

        DO NOT include any explanations or additional text outside the JSON response.
    """
    description="Generates professional emails with structured subject and body",
    output_schema=EmailContent,
    output_key="email"
)
```

위처럼 agent가 할일과 어떤 형태로 값을 뱉어내야 하는지 설정해주면 나의 대답에 대해 내가 원하는 형식으로 결과 값을 만들어서 뱉어준다.

## Session, State & Runner

This example demonstrates how to create and manage stateful sessions in the Agent Development Kit (ADK), enabling your agents to maintain context and remember user information across interactions.

user message --> session --> Agents --> Agent --> LLM --> Update Session --> Agent Response

### 사용 가능한 Memory 종류
- database
- inmemory
- vertexai

```python
from google.adk.sessions import InMemorySessionService
from google.genai import types
from question_answering_agent import question_answering_agent

load_dotenv()

# Create a new session service to store state
session_service_stateful = InMemorySessionService()

# Create the root agent
question_answering_agent = Agent(
    name="question_answering_agent",
    model="gemini-2.0-flash",
    description="Question answering agent",
    instruction="""
        You are a helpful assistant that answers questions about the user's preferences.

        Here is some information about the user:
        Name:
        {user_name}
        Preferences:
        {user_preferences}
    """,
)

initial_state = {
    "user_name" : "Brandon Hancock",
    "user_preferences": """
        I like to play Pickleball, Disc Golf, and Tennis.
        My favorite food is Mexican.
        My favorite TV show is Game of thrones.
        Loves it when people like and subscribe to his YouTube channel.
    """
}

# Create a NEW session
APP_NAME = "Brandon Bot"
USER_ID = "brandon_hancock"
SESSION_ID = str(uuid.uuid4())
stateful_session = session_service_stateful.create_session(
    app_name=APP_NAME,
    user_id=USER_ID,
    session_id=SESSION_ID,
    state=initial_state,
)
print("CREATED NEW SESSION:")
print(f"\tSession ID: {SESSION_ID}")

runner = Runner(
    agent=question_answering_agent,
    app_name=APP_NAME,
    session_service=session_service_stateful,
)

new_message = types.Content(
    role="user", parts=[types.Part(text="What is Brandon's favorite TV show?")]
)

for event in runner.run(
    user_id=USER_ID,
    session_id=SESSION_ID,
    new_message=new_message,
):
    if event.is_final_response():
        if event.content and event.content.parts:
            print(f"Final Response: {event.content.parts[0].text}")

print("==== Session Event Exploration ====")
session = session_service_stateful.get_session(
    app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
)

# Log final Session state
print("=== Final Session State ===")
for key, value in session.state.items():
    print(f"{key}: {value}")
```

## Persistant Storage
- 지금껏 나누었던 대화내용을 로컬 저장소에 저장해서 새롭게 app을 띄워도 이전에 어떤 이야기를 나눴는지 알 수 있도록 해주는 기술
- 나의 대화 기록에 맞춰 대답을 하게 해주려면 해당 기술이 필요하다
- InMemorySessionService는 앱을 새로 띄울때마다 세션이 초기화 되어 내가 이전 세션에서 어떤 대화를 나눴는지 알 수 없다.


## Multi-Agent
- CrewAI, LangChain과 다르게 여러 Agent를 통해서 답을 얻고 그 답들을 조합해서 하나의 답을 뱉어내는 것이 아니라, 여러 Root Agent가 있고 여러 sub agents들을 두는 방식이며 Root Agent에서 사용자의 질문에 대해 어떤 Agent가 가장 답을 잘할지 고르고 그 Agent를 활용해서 답을 도출하는 형태.

- 사용자 --> Root-Agent 
    ```shell
        --> Agent1
        --> Agent2
        --> Agent3
        --> Agent4
        ...
    ```
--> 사용자의 요청에 적절한 Agent 고르고 해당 Agent로 답 도출 --> response

