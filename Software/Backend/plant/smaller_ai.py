import logging
from typing import Annotated, TypedDict

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.runnables.config import RunnableConfig
from agent_tools import basic_tools


logger = logging.getLogger(__name__)


class BasicState(TypedDict):
    plant_type: str
    messages: Annotated[list[BaseMessage], add_messages]


class SimpleAgent:
    def __init__(self, plant_type: str, llm: ChatOpenAI, plant_id: int) -> None:
        self.plant_type = plant_type
        self.llm = llm
        self.plant_id = plant_id

        self.call_count = 0
        self.llm_with_tools = self.llm.bind_tools(basic_tools())
        self.agent_prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a sentient {plant_type}. 
                    You will be given sensor information, and you need to respond based on that information. 
                    Dont say anything about numbers and units, just focus on the plants feelings and needs based on that""",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )
        self.llm_with_tools = self.llm.bind_tools(basic_tools())
        self.graph = self._create_agent_workflow()

    def reasoner(self, state: BasicState) -> BasicState:
        logger.info(f"Reasoning for plant type: {self.plant_type}")
        finalized_prompt = self.agent_prompt_template.invoke(
            {
                "plant_type": state["plant_type"],
                "messages": state["messages"],
            }
        )
        messages = self.llm_with_tools.invoke(finalized_prompt)
        state["messages"].append(messages)
        return state

    def _create_agent_workflow(self) -> CompiledGraph:
        graph = StateGraph()
        graph.add_node("reasoner", self.reasoner)
        graph.add_node("tools", ToolNode(tools=basic_tools()))
        graph.set_entry_point("reasoner")
        graph.add_conditional_edges(
            "reasoner",
            tools_condition,
        )
        graph.add_edge("tools", "reasoner")
        graph.add_edge("reasoner", END)
        return graph.compile()

    def run(self, chat_history: list[BaseMessage] = []) -> dict:
        logger.info(f"Starting agent run. Call count: {self.call_count}")
        state = {
            "plant_type": self.plant_type,
            "messages": chat_history,
        }
        self.call_count += 1
        config = RunnableConfig(configurable={"thread_id": f"{self.plant_id}_{self.call_count}"})
        output = self.graph.invoke(state, config)
        messages = output.get("messages")
        if messages:
            message = messages[-1].content
        else:    
            logger.warning("No messages returned from agent")
            message = ""
        return {"final_message": message}

            