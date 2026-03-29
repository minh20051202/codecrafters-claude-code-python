import argparse
import os
import sys
import json
import subprocess
from typing import List

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionToolUnionParam,
    ChatCompletionUserMessageParam,
    ChatCompletionFunctionToolParam,
)

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    user_message: ChatCompletionUserMessageParam = {"role": "user", "content": args.p}

    messages: List[ChatCompletionMessageParam] = [user_message]

    read_tool: ChatCompletionFunctionToolParam = {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        },
    }

    write_tool: ChatCompletionFunctionToolParam = {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                }
            }   
        }
    }

    bash_tool = {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute"
                    }
                }
            }
        }
    }

    tools: List[ChatCompletionToolUnionParam] = [read_tool, write_tool, bash_tool]
    
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
        )
        
        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")
        
        message = chat.choices[0].message

        messages.append(message)

        for tc in message.tool_calls or []:
            args = json.loads(tc.function.arguments)
            if tc.function.name == "Read":
                with open(args["file_path"], "r") as f:
                    content = f.read()
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": content
                    })
            if tc.function.name == "Write":
                with open(args["file_path"], "w") as f:
                    f.write(args["content"])
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": args["content"]
                    })
            if tc.function.name == "Bash":
                cmd = args["command"]
                result = subprocess.run(cmd.split(), capture_output=True, text=True)
                if result.returncode == 0:
                    output = result.stdout.strip()
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": output
                    })
                else:
                    error = result.stderr.strip()
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": error
                    })
        if not chat.choices[0].message.tool_calls:
            print(chat.choices[0].message.content)
            break


if __name__ == "__main__":
    main()
