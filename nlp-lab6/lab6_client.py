import requests
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

llm = ChatOpenAI(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
    api_key="dummy",
    temperature=0.7
)

@tool
def fetchURL(url: str) -> str:
    """Fetch the content of a URL and return the text. If the content is binary (image, PDF, etc.), return a message to think again."""
    try:
        response = requests.get(url, timeout=10)
        content_type = response.headers.get('Content-Type', '')
        
        if any(binary_type in content_type for binary_type in ['image/', 'application/pdf', 'audio/', 'video/']):
            return "This is binary content. Please think again and ask for a text-based URL."
        
        return response.text[:2000]
    except Exception as e:
        return f"Error fetching URL: {str(e)}"

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that can fetch web pages. Use the fetchURL tool when the user asks about website content."),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

tools = [fetchURL]
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def chat_with_agent():
    print("=== AI Assistant with fetchURL tool ===")
    print("Type 'quit' to exit\n")
    
    chat_history = []
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() == 'quit':
            break
        
        try:
            response = agent_executor.invoke({
                "input": user_input,
                "chat_history": chat_history
            })
            
            print(f"\nAssistant: {response['output']}\n")
            
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=response['output']))
            
        except Exception as e:
            print(f"\nError: {e}\n")

if __name__ == "__main__":
    chat_with_agent()
