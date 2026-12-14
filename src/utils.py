import asyncio
import datetime
from dataclasses import dataclass, field
import numpy
import dspy
import json
import time
from colorama import Fore, Style

from src.log import log_internal_event, log_error

@dataclass
class Task:
    """A payload containing a task"""
    title: str = field(metadata={"description": "Title of the task. Must include the name of the entities involved, to avoid ambiguities with other, similar tasks applied to other entities."})
    task: str = field(metadata={"description": "Detailed instructions on what the task should do."})
    kind: str = field(metadata={"description": "The kind of task."})
    # kind: str = field(metadata={"description": "The kind of task. Only kind 'simple' is allowed."})
    # ttl: int = field(metadata={"description": "How long a report from this task should be considered valid, in minutes."})
    # parallel: bool = field(default=False, metadata={"description": "True if the task can run in parallel with the rest."})
    status: str = "sleeping"

    imports: list["Task"] = field(default_factory=list)
    parents: list["Task"] = field(default_factory=list)
    children: list["Task"] = field(default_factory=list)

    # memory: list[dict] = field(default_factory=list)
    output: str = None
    timestamp: str = None
    # # # # # dependencies field allows the LLM to write coherent architectures
    # # # # dependencies: list[str] = field(metadata={"description": "Titles of previous tasks that this task would benefit from knowing about."})
    # # # # def __post_init__(self):
    # # # #     if self.dependencies is None:
    # # # #         self.dependencies = []

class CompactTool(dspy.Tool):
    def __str__(self):
        params = ", ".join(self.args)
        return f"{self.name}({params}) — see `describe_tools` for details."

@dataclass
class ToolCall:
    """Data structure containing a valid tool call"""
    # root_problem: str = field(metadata={"description": "Cite an existing root problem to attach to, or name a new one."})
    # goal: str = field(metadata={"description": "What led to this call."})
    goal: str = field(metadata={"description": "What the call is meant to achieve."})
    # predicted_outcome: str
    # change: bool = field(metadata={"description": "True if the call makes a potentially breaking change. False otherwise."})
    risky: bool = field(metadata={"description": "True if the call is potentially destructive. False otherwise."})
    name: str = field(metadata={"description": "Name of the tool to call."})
    args: dict = field(default_factory=dict, metadata={"description": "Arguments of the tool call"})
    # readonly: bool = field(metadata={"description": "True if the call is a read only operation. False otherwise."})
    # affects_user: bool = field(metadata={"description": "True if the call makes changes to the property of the user. False otherwise."})
    # requires_approval: bool = field(metadata={"description": "True if the user should approve this call first. False otherwise."})

@dataclass
class Action:
    """Structured action (high level ToolCall) to be used in trajectories"""
    # goal: str
    name: str
    args: dict
@dataclass
class Trajectory:
    """Structured actions made by agents"""
    actions: list[Action]
    predicted_outcome: str
    observed_outcome: str = None
@dataclass
class Problem:
    """Self-evolving memory"""
    root_problem: str
    attempts: list[Trajectory]

@dataclass
class Metrics:
    """Model metrics"""
    sizes: list[int]                # max size reached by each context
    reuses: list[float]       # avg token/char reuse rate
    last_action_time: float = time.time()
    actions: int = 0        # total amount of actions taken
    elapsed_time: float = 0         # total elapsed time between actions
    apm: float = 0
@dataclass
class State:
    """The state of an Optimus instance"""
    lm: dspy.LM     # For debugging
    filepath: str   # where to persist memory
    tasks: dict[str, Task]                          # this is like RAM
    qna: dict
    root: Task    # the root task
    parent: Task  # the parent task
    current: Task # the current task
    # discovered_tools: list[str] # used to track discovered tools in a context
    # approval: bool      # whether to ask for tool and agents approval
    goal: str  # the current goal for the situation
    situation: dict
    resolution: str
    situation_event: asyncio.Event      # user providing a feedback to some situation
    control_event: asyncio.Event        # pause/resume/checkpoint operations
    tokens: asyncio.Queue
    actions: asyncio.Queue
    trajectory: list[ToolCall]
    job: asyncio.Task
    error: str          # last error
    metrics: Metrics    # track RCS metrics
    # sim: list           # self-evolving memory
    memory: list
    historical_memory: list      # non-connected list of tool outputs, for historical search
    paused: bool = False   # pause button
    # session: list[dict]

# # # # class RecoveringReAct(dspy.ReAct):  
# # # #     def __init__(self, signature, tools, max_iters=20):  
# # # #         super().__init__(signature, tools, max_iters)  
  
# # # #         class _RecoveringPredict(dspy.Predict):  
# # # #             def __init__(self, inner):  
# # # #                 super().__init__(inner.signature)  
# # # #                 # Adopt inner's state wholesale: lm, demos, config,  
# # # #                 # fields, stage, traces, ...  
# # # #                 self.__dict__.update(inner.__dict__)  
  
# # # #             def _recover(self, err):  
# # # #                 return dspy.Prediction(  
# # # #                     next_thought=f"Output failed to parse: {err}",  
# # # #                     tool_calls=dspy.ToolCalls.from_dict_list(  
# # # #                         [{"name": "__format_error__", "args": {}}]  
# # # #                     ),  
# # # #                 )  
  
# # # #             def forward(self, **kwargs):  
# # # #                 try:  
# # # #                     return super().forward(**kwargs)  
# # # #                 except (AdapterParseError, ValueError) as err:  
# # # #                     return self._recover(err)  
  
# # # #             async def aforward(self, **kwargs):  
# # # #                 try:  
# # # #                     return await super().aforward(**kwargs)  
# # # #                 except (AdapterParseError, ValueError) as err:  
# # # #                     return self._recover(err)  
  
# # # #         self.react = _RecoveringPredict(self.react)

def update_action_metrics(state: State, action_count: int):
    """Update the action metrics"""
    log_internal_event(f"[OPTIMUS] Updating action metrics: {action_count} actions.")
    # Update action metrics
    state.metrics.actions += action_count
    state.metrics.elapsed_time += (time.time() - state.metrics.last_action_time)
    state.metrics.apm = (state.metrics.actions / state.metrics.elapsed_time) * 60
    # # state.metrics.time += time.time() - state.metrics.last_action_time
    # if state.metrics.last_action_time is not None:
    #     latest_apm = float(action_count) / (time.time() - state.metrics.last_action_time) * 60
    #     log_internal_event(f"[OPTIMUS] Latest apm is {latest_apm}")
    #     if state.metrics.apm == 0:
    #         state.metrics.apm = latest_apm
    #     else:
    #         # avg between current apm and new apm
    #         state.metrics.apm = (state.metrics.apm + latest_apm) / 2.0
    # state.metrics.last_action_time = time.time()
    log_internal_event(f"[OPTIMUS] Average apm is {state.metrics.apm}")


def prettify_chunk(chunk: dspy.streaming.StreamResponse):
    """Wrap a chunk with colors"""
    if chunk.signature_field_name == "next_thought":
        return Fore.GREEN + chunk.chunk
    elif "tool" in chunk.signature_field_name:
        return Fore.YELLOW + chunk.chunk
    else:
        return Style.RESET_ALL + chunk.chunk

async def stream_dspy_program(state: State, queues: list[asyncio.Queue], module: dspy.Module, **kwargs):
    """
    Output streaming util for DSPy programs.
    Args:
        module: DSPy module to run
        **kwargs: list of kwargs corresponding to the signature inputs
    
    Return:
        a Prediction object containing the signature outputs
    """
    # Wrap module around streamer
    streamer = dspy.streamify(
        program=module,
        is_async_program=True,
        # stream_listeners=None,
        stream_listeners=[
            dspy.streaming.StreamListener(
                signature_field_name=output_field_key,
                predict=predictor,
                predict_name=name,
                allow_reuse=True,   # agents call their predictors repeatedly
            )
            for name, predictor in module.named_predictors()
            for output_field_key in predictor.signature.output_fields.keys()
        ]
    )
    # Run program=module+arguments and stream output fields
    try:
        # prediction = dspy.Prediction(answer="", optimized_task=state.current.task)
        prediction = dspy.Prediction(answer="")
        async for chunk in streamer(**kwargs):          # pass signature values to module inside streamer
            # log_error(f"Got chunk: {chunk}")
            if isinstance(chunk, dspy.streaming.StreamResponse):
                # when multi-output, chunk.signature_field_name is the name of the output that the chunk belongs to
                pretty_chunk = prettify_chunk(chunk)
                print(pretty_chunk, end="", flush=True)
                # print(pretty_chunk, flush=True)
                # print(type(chunk).__name__, time.monotonic(), flush=True)
                for queue in queues:
                    # await queue.put({"task": kwargs["task"]["title"], "data": chunk})
                    await queue.put({"task": state.current.title, "data": chunk})
            # elif isinstance(chunk, dspy.streaming.StatusMessage):
            #     for queue in queues:
            #         await queue.put({"task": state.current.title, "data": chunk})
            elif isinstance(chunk, dspy.Prediction):      # the last chunk with final response is a Prediction
                prediction = chunk
    except* AttributeError as eg:
        if isinstance(eg, BaseExceptionGroup):
            for e in eg.exceptions:
                # except* unwraps any exceptions raised under BaseExceptionGroup, which happens with dspy.RLM
                log_error(f"Streaming error: {e}")
        else:
            log_error(f"Streaming error: {e}")
        pass    # skip current bug where some dspy.RLM predictors have broken chunks
    return prediction

def require_approval(state: State, tool: dspy.Tool, goal: str):
    """Simple wrapper for human approval of tool call"""
    async def wrapped(**kwargs):
        # # Store tool approval request to memory
        # state.memory.append(
        #     {
        #         "task": state.current.title,
        #         "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        #         "source": "tool-approval-request",
        #         "input": goal,
        #         "output": f"{tool.name}({", ".join(kwargs)})"
        #         # "output": ADD USER FEEDBACK HERE
        #     }
        # )

        original_situation = state.situation.copy()    # shallow copy, references to memories are still shared
        state.situation = {
            "type": "tool-approval",
            "root": state.root.title,
            "task": state.current.title,
            "tool": tool.name,
            "args": kwargs,
            "justification": goal,
            "memory": state.current.memory
        }
        log_internal_event(f"[SITUATION] {state.situation}")
        await state.situation_event.wait()
        state.situation = original_situation
        state.situation_event.clear()
        state.situation = None
        if not state.resolution:    # No feedback from user = approved
            return await tool.acall(**kwargs)
        else:
            feedback = f"Tool call {tool.name}({", ".join(kwargs)}) denied. Reason: {state.resolution}"
            log_error(feedback)
            # Only thing worth remembering is why the user refused the tool call
            state.current.memory += [
                {
                    "task": state.current.title,
                    "source": "user",
                    "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                    "input": goal,
                    "output": feedback,
                    "procedural": True
                }
            ]
            return feedback
    return wrapped

async def self_learn(state: State, tasks: list[Task]):
    """Run a self-learning iteration on the given tasks, sharing the dataset"""
    log_internal_event(f"[Optimus] Self learning task {[task.title for task in tasks]}")
    original_states = {}
    try:
        state.learn_flag = True
        # Shared dataset without repeats
        dataset = []
        for task in tasks:
            dataset += state.tasks[task.title]["dataset"]
            # state.tasks[task.title]["dataset"] = []     # consume lessons in dataset
            # log_internal_event(f"[RECURSE] Original state of [{task.title}] is [{state.tasks[task.title]["state"]}]")
            original_states[task.title] = state.tasks[task.title]["state"]  # remember original state
            state.tasks[task.title]["state"] = "learning"                   # flag task as learning
        # dataset = list(set(dataset))

        if len(state.tasks[task.title]["dataset"]) > 0:
            for task in tasks:
                log_internal_event(f"[RECURSE] Updating task [{task.title}] with dataset {json.dumps(dataset, indent=4)}")
                # merge = dspy.ChainOfThought("old_task, updates: list, focus -> updated_task")
                merge = dspy.ChainOfThought("old_task, updates: list-> updated_task")
                # TODO: work on this because it's not really that good for longer use
                merging = await merge.acall(
                    # old_task=task.task,
                    old_task=task.title,        # always refer to original task
                    # knowledge is propagated from parent
                    updates=dataset,
                    # focus=task.title        # keep focus on original task
                )
                task.task = merging.updated_task
                state.tasks[task.title]["old_task"] = state.tasks[task.title]["task"]
                # state.tasks[task.title]["task"] += f"\n\n{merging.updated_task}"
                # task.task += f"\n\n{merging.updated_task}"
                state.tasks[task.title]["task"] = merging.updated_task
                task.task = merging.updated_task
    finally:
        # restore original states
        for task in tasks:
            # log_internal_event(f"[RECURSE] Restoring {original_states[task.title]} state for [{task.title}]")
            state.tasks[task.title]["state"] = original_states[task.title]
