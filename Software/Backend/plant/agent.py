import logging
from typing import Annotated, TypedDict

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.graph import CompiledGraph

# from IPython.display import Image, display
from langgraph.prebuilt import ToolNode
from numpy import pad
import helper as helper
from agent_tools import get_tools
from emotional_model import EmotionalResponse, PadValues

# Set up logging
logger = logging.getLogger(__name__)


class PlantState(TypedDict):
    plant_type: str  # The type of plant
    messages: Annotated[list[BaseMessage], add_messages]  # Chat history
    pad_before: PadValues # The PAD values before last appraisal
    emotional_model: EmotionalResponse  # The emotional model
    first_appraisal: bool  # Whether this is the first appraisal or not


class PlantAgent:
    def __init__(
        self,
        plant_type: str,
        llm: ChatOpenAI,
        emotional_model: EmotionalResponse,
        plant_id: int,
    ) -> None:
        self.plant_type = plant_type
        self.emotional_model = emotional_model
        self.call_count = 0
        self.plant_id = plant_id

        self.llm = llm
        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(get_tools())

        # Create workflow
        self.app = self._create_agent_workflow()

        self.agent_prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a sentient {plant_type}. Your responses should reflect your current state and environment without explicitly mentioning technical terms that you will receive or percentages from the sensors. Keep your responses brief and natural, focusing on your needs and observations as a plant. Use the available tools to address your needs or improve your condition.",
                ),
                ("system", "Your emotional state (PAD values): {emotionality}"),
                ("system", "Your emotional episodes: {current_episodes}"),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

    def appraise(self, state: PlantState) -> PlantState:
        logger.info("Performing appraisal")
        if state["first_appraisal"]:
            logger.info("First appraisal")
            input_text = str(state["messages"][-1].content)
            state["emotional_model"].appraise(input_text)
            return {
                "plant_type": state["plant_type"],
                "messages": state["messages"],
                "pad_before": state["emotional_model"].get_pad(),
                "emotional_model": state["emotional_model"],
                "first_appraisal": False,
            }
        else:
            logger.info("Second appraisal")
            input_text = str(state["messages"][-1].content)
            state["emotional_model"].appraise(input_text)
            return state

    def reasoner(self, state: PlantState) -> PlantState:
        logger.info("performing reasoning on input")
        finalized_prompt = self.agent_prompt_template.invoke(
            {
                "plant_type": state["plant_type"],
                "emotionality": state["emotional_model"].get_pad(),
                "current_episodes": state["emotional_model"].get_episodes(),
                "messages": state["messages"],
            }
        )
        messages = self.llm_with_tools.invoke(finalized_prompt)
        state["messages"].append(messages)
        return state

    def _create_agent_workflow(self) -> CompiledGraph:
        workflow = StateGraph(PlantState)

        workflow.add_node("appraise", self.appraise)
        workflow.add_node("reasoner", self.reasoner)
        workflow.add_node("tools", ToolNode(tools=get_tools()))
        workflow.add_node("second_appraise", self.appraise)
        workflow.add_conditional_edges(
            "reasoner",
            helper.tools_condition,
        )
        workflow.set_entry_point("appraise")
        workflow.add_edge("tools", "reasoner")
        workflow.add_edge("appraise", "reasoner")
        workflow.add_edge("second_appraise", END)

        return workflow.compile()

    def run(self, chat_history: list[BaseMessage] = []) -> dict[str, str | PadValues]:
        logger.info(f"Starting agent run. Call count: {self.call_count}")

        initial_state = PlantState(
            messages=chat_history,
            plant_type=self.plant_type,
            pad_before=PadValues(pleasure=0.0, arousal=0.0, dominance=0.0),
            emotional_model=self.emotional_model,
            first_appraisal=True,
        )

        config = RunnableConfig(
            configurable={"thread_id": f"{self.plant_id}_{self.call_count}"}
        )
        output = self.app.invoke(input=initial_state, config=config)

        messages = output.get("messages")
        if messages:
            final_message = messages[-1].content
        else:
            logger.warning("No messages returned from agent")
        
        pad_before = output.get("pad_before")
        if pad_before is None:
            logger.warning("PAD values not returned from agent")
            pad_before = PadValues(pleasure=0.0, arousal=0.0, dominance=0.0)
        else: 
            PadValues(pleasure=pad_before["pleasure"],arousal= pad_before["arousal"], dominance=pad_before["dominance"])
        logger.info(f"Agent run completed. Final message: {final_message}")
        self.call_count += 1

        return {
            "pad_before": pad_before,
            "final_message": final_message,
        }
