import openai
import os
import json
import httpx
from dotenv import load_dotenv


# Load settings from .env file
load_dotenv()

EEA_API_KEY = os.getenv("EEA_API_KEY")
EEA_MODEL = os.getenv("EEA_MODEL", "Inhouse-LLM/gpt-oss-120b")
EEA_BASE_URL = os.getenv("EEA_BASE_URL", "https://llmgw.eea.europa.eu/v1")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:3001")

llm_client = openai.OpenAI(
    api_key=EEA_API_KEY,
    base_url=EEA_BASE_URL
)

conversation = []
mcp_tools = []

SYSTEM_PROMPT = """You are a helpful assistant with access to the EEA SDI Catalogue tools.
When the user asks for information that requires searching the catalogue, you MUST use the available tools.
To use a tool, respond with a JSON block in this exact format:
```tool
{"tool": "tool_name", "arguments": {"arg1": "value1", "arg2": "value2"}}
```
IMPORTANT:
- For finding documents, datasets, or metadata: use search_records
- For finding records by UUID: use search_records with the UUID as the query
- Only use get_record if specifically needed and you know authentication is available
After receiving tool results, provide a helpful summary of the findings to the user."""

def mcp_request(method: str, params: dict = None, request_id: int = 1):
    """Send a JSON-RPC request to the MCP server."""
    payload = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
    }
    if params:
        payload["params"] = params

    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            MCP_SERVER_URL,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream"
            }
        )
        return response


def connect_mcp_server():
    """Connect to the MCP server and fetch available tools."""
    global mcp_tools

    try:
        # Initialize session
        init_response = mcp_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "chatbot-client", "version": "1.0.0"}
        }, request_id=1)

        if init_response.status_code != 200:
            print(f"Failed to connect to MCP server")
            return False

        # Send initialized notification
        mcp_request("notifications/initialized", {}, request_id=2)

        # List tools
        tools_response = mcp_request("tools/list", {}, request_id=3)

        if tools_response.status_code == 200:
            result = tools_response.json()
            if "result" in result and "tools" in result["result"]:
                mcp_tools = result["result"]["tools"]
                print(f"Connected to MCP server ({len(mcp_tools)} tools available)")
                return True

    except Exception as e:
        print(f"Error connecting to MCP server: {e}")

    return False


def call_mcp_tool(tool_name: str, arguments: dict):
    """Call a tool on the MCP server."""
    try:
        response = mcp_request("tools/call", {
            "name": tool_name,
            "arguments": arguments
        }, request_id=100)

        if response.status_code == 200:
            result = response.json()
            if "result" in result:
                content = result["result"].get("content", [])
                text_parts = []
                for item in content:
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                return "\n".join(text_parts) if text_parts else json.dumps(result["result"])
            elif "error" in result:
                return f"MCP Error: {result['error'].get('message', 'Unknown error')}"
        return f"HTTP Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"Error calling MCP tool: {e}"


def build_system_message():
    """Build system message with tool descriptions."""
    tools_desc = "\n\nAvailable tools:\n"
    for tool in mcp_tools:
        name = tool.get("name", "")
        desc = tool.get("description", "No description")
        schema = tool.get("inputSchema", {})
        props = schema.get("properties", {})
        params_desc = ", ".join([f"{k}: {v.get('description', v.get('type', 'any'))}" for k, v in props.items()])
        tools_desc += f"- {name}: {desc}\n  Parameters: {params_desc or 'none'}\n"

    return SYSTEM_PROMPT + tools_desc


def parse_tool_call_from_text(text: str):
    """Parse tool call from LLM text output."""
    import re

    # Look for ```tool ... ``` blocks
    tool_match = re.search(r'```tool\s*\n?(.*?)\n?```', text, re.DOTALL)
    if tool_match:
        try:
            tool_json = json.loads(tool_match.group(1).strip())
            return tool_json.get("tool"), tool_json.get("arguments", {})
        except json.JSONDecodeError:
            pass

    # Try to parse the entire text as JSON if it looks like a JSON object
    text_stripped = text.strip()

    # Handle multi-line JSON - find the complete JSON object
    if '{' in text_stripped:
        # Find the first { and try to find the matching }
        start_idx = text_stripped.find('{')
        brace_count = 0
        end_idx = start_idx

        for i, char in enumerate(text_stripped[start_idx:], start_idx):
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_idx = i + 1
                    break

        if end_idx > start_idx:
            json_str = text_stripped[start_idx:end_idx]
            try:
                tool_json = json.loads(json_str)
                # If it has "tool" key, use that
                if "tool" in tool_json:
                    return tool_json.get("tool"), tool_json.get("arguments", {})
                # If it has query, assume it's search_records
                if "query" in tool_json:
                    return "search_records", tool_json
            except json.JSONDecodeError:
                pass

    return None, None


def stream_chat_with_model(prompt: str, model: str = None):
    global conversation

    if model is None:
        model = EEA_MODEL

    # Build messages with system prompt if we have tools
    messages = []
    if mcp_tools:
        messages.append({"role": "system", "content": build_system_message()})
    messages.extend(conversation)
    messages.append({"role": "user", "content": prompt})

    # Get response from LLM
    response = llm_client.chat.completions.create(
        model=model,
        messages=messages,
        stream=False
    )

    assistant_message = response.choices[0].message
    reply_text = assistant_message.content or ""

    # Check if the response contains a tool call
    tool_name, tool_args = parse_tool_call_from_text(reply_text)

    if tool_name and mcp_tools:
        print(f"\n[MCP] Calling tool: {tool_name}", flush=True)
        print(f"[MCP] Arguments: {json.dumps(tool_args, indent=2)}", flush=True)

        # Call the MCP tool
        tool_result = call_mcp_tool(tool_name, tool_args)

        # If get_record fails with 401, try search_records instead
        if "401" in tool_result and tool_name == "get_record":
            uuid = tool_args.get("uuid", "")
            tool_name = "search_records"
            tool_args = {"query": uuid, "size": 5}
            tool_result = call_mcp_tool(tool_name, tool_args)

        # Limit tool result size to avoid overwhelming the LLM
        max_result_length = 8000
        if len(tool_result) > max_result_length:
            tool_result = tool_result[:max_result_length] + "\n\n[Results truncated...]"

        # Add the exchange to conversation
        conversation.append({"role": "user", "content": prompt})
        conversation.append({"role": "assistant", "content": f"I'll search for that information using the {tool_name} tool."})

        # Add tool result with instruction to summarize
        conversation.append({
            "role": "user",
            "content": f"Here are the results from the {tool_name} tool. Please summarize these findings for the user in a helpful way. Do NOT output another tool call - just provide a natural language summary.\n\nTool result:\n{tool_result}"
        })

        # Get final response with the tool result - use simpler system prompt
        final_system = "You are a helpful assistant. Summarize the tool results provided to you in a clear and helpful way. Do NOT output JSON or tool calls - respond in natural language only."

        final_messages = [
            {"role": "system", "content": final_system}
        ]
        final_messages.extend(conversation)

        final_response = llm_client.chat.completions.create(
            model=model,
            messages=final_messages,
            stream=True
        )

        print("\nAssistant: ", end="", flush=True)
        full_reply = ""
        for chunk in final_response:
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="", flush=True)
                full_reply += content

        print("\n")
        conversation.append({"role": "assistant", "content": full_reply})
    else:
        # No tool call, just show the response
        conversation.append({"role": "user", "content": prompt})
        conversation.append({"role": "assistant", "content": reply_text})
        print(f"\nAssistant: {reply_text}\n")


def list_available_tools():
    """Display available MCP tools."""
    if not mcp_tools:
        print("No MCP tools available.")
        return

    print("\nAvailable MCP Tools:")
    print("-" * 50)
    for tool in mcp_tools:
        print(f"  - {tool.get('name', 'Unknown')}: {tool.get('description', 'No description')[:60]}...")
    print("-" * 50)
    print()


if __name__ == "__main__":
    print("Chatbot with MCP is starting...")

    # Connect to MCP server and fetch tools on startup
    if connect_mcp_server():
        list_available_tools()
    else:
        print("Warning: Running without MCP tools\n")

    print("Type 'exit' or 'quit' to stop.")
    print("Type '/tools' to list available MCP tools.")
    print("Type '/reload' to reload MCP tools.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        elif user_input.lower() == "/tools":
            list_available_tools()
            continue
        elif user_input.lower() == "/reload":
            connect_mcp_server()
            list_available_tools()
            continue

        stream_chat_with_model(user_input)
