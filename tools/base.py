from typing import Callable

class Tool:
    def __init__(
            self,
            name: str,
            description: str,
            parameters: dict,
            handler: Callable,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler

    def schema(self) -> dict: 
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }