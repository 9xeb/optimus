import asyncio
import datetime
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
import time

import numpy
import dspy
# from dspy.utils.usage_tracker import track_usage

from src.log import log_internal_event, log_error
from src.utils import stream_dspy_program, State, Task, update_action_metrics, self_learn
from src.react import OAgent

class RCS(dspy.Module):
    """
    Context Segmentation in DSPy. Based on the paper submitted at RAISE 2026, with a few twists:
        1. give_up tool is replaced with self.user;
        2. run_strategy tool is replaced with self.agents, enabling more sophisticated architectures to spawn;
        3. async design, to integrate RCS into real world systems.

    As RCS works the problem, it updates a shared internal state and evolves agent architecture.
    """

    # class ObserveTools(dict):
    #     """
    #     Class to mutate how dspy.ReAct handles wrong tool names.
    #     By default, dspy.ReAct crashes the agent.
    #     This lets weaker LLMs observe their mistakes.
    #     """
    #     def __missing__(self, name):
    #         log_internal_event(f"[RCS] LLM did not wrap tool: {name}. Letting it observe the mistake.")
    #         raise KeyError(
    #             f"You must wrap `{name}` with `run_tools`."
    #         )

    def __init__(self, state: State, tools: list[dspy.Tool] = None, info: list = None):
        super().__init__()

        self.info = info if info else {}    # additional info to always pass to agents
        self.external_tools = tools if tools else []
        self.external_tools_dict = {
            tool.name: tool
            for tool in tools
        }
        self.state = state
        self.events = {}            # dictionary of events
        # self.transferable_lessons = []

        log_internal_event(f"[RCS] Building standard signature")
        # self.standard_signature = "info: list, task: dict -> answer"
        # self.standard_signature = dspy.Signature(
        #     "info: list, task -> answer, tips: list = []",
        #     instructions="""
        #     Perform the task given the available info.
        #     Provide two outputs: an answer, and some tips to minimize mistakes, if any, in future trajectories.
        #     """
        # )
        # log_internal_event(f"[RCS] Building explorer module")
        # self.explore = dspy.ReAct(
        #     signature=self.standard_signature,
        #     tools=[dspy.Tool(self.agents), dspy.Tool(self.user)]
        # )

        # TODO: decision model loop
        # self.agents = DeAct(
        #     # Signature is implicitly the task
        #     tools=self.external_tools
        # )

        self.state.parent = None     # Task focus, used to connect dependencies
        self.awakened_list = []

    # def forward(self, task, **kwargs):
    #     """
    #     Expand on explorer-worker segmentation with knowledge_base
    #     """
    #     exploration = self.agents(
    #         tasks=[Task(title=task, task=task, kind="root", dependencies=[], ttl=60)]
    #     )
    #     log_internal_event(f"Sync NOT Stored answer to: {json.dumps([task], indent=4, default=str)} in dataset.")
    #     return dspy.Prediction(report=exploration[0]["report"])

    async def aforward(self, task, **kwargs):
        """
        Run RCS program asynchronously.

        1. Re-Route to existing task if present.
        2. Grow new root task otherwise.
        3. When the root task is done, waits for user review in self.state
        4. If review is not empty, grow a new root task dependent on the previous root task        
        """
        self.state.error = None
        try:
            # # Reset ephemeral dependencies
            for existing_task in list(self.state.tasks.keys()):
                if self.state.tasks[existing_task]["kind"] == "root":
                    log_internal_event(f"[RCS] Remove ephemeral dependencies of [{existing_task}]")
                    self.state.tasks[existing_task]["dependencies"] = [
                        dependency
                        for dependency in self.state.tasks[existing_task]["dependencies"]
                        if self.state.tasks.get(dependency) and self.state.tasks[dependency]["kind"] == "root"
                    ]
            log_internal_event("[RCS] Remove all ephemeral tasks")
            self.state.tasks = {
                key: value
                for key,value in self.state.tasks.items()
                if self.state.tasks[key]["kind"] == "root"
            }

            # # # # previous_root_tasks = []
            while task:
                self.awakened_list = []     # reset working memory
                self.state.trajectory = []
                # self.state.trajectory = []  # reset trajectory

                log_internal_event(f"[RCS] Calling agent for [{task}]")
                # First, decide to either reuse a task or grow a new one
                root_tasks = [
                    title
                    for title,task in self.state.tasks.items()
                    if task["kind"] == "root"
                ]
                if task in root_tasks:
                    # Case 1: reuse known task
                    log_internal_event(f"[RCS] Picking known root task: [{task}]")

                    # Rebuild task's payload
                    task_payload = Task(
                        title=task,
                        task=self.state.tasks[task]["task"],
                        kind=self.state.tasks[task]["kind"],
                        # dependencies=self.state.tasks[task]["dependencies"],
                        # only reuse dependencies that are not expired, unless they are a root task
                        # # # # dependencies=[
                        # # # #     dependency
                        # # # #     for dependency in self.state.tasks[task]["dependencies"]
                        # # # #     if self.state.tasks[dependency]["kind"] == "root"
                        # # # #     # if not self.is_task_expired(dependency) or self.state.tasks[dependency]["kind"] == "root"
                        # # # # ],
                        ttl=self.state.tasks[task]["ttl"]
                    )

                    # Refine the task's prompt if tier is zero (examples changed)
                    # Basically a hybrid optimization with human in the loop
                    # if self.state.tasks[task]["tier"] == 0:
                    # # # # if len(
                    # # # #     self.state.tasks[task]["dataset"] +
                    # # # #     self.state.tasks[task]["tips"] +
                    # # # #     self.state.tasks[task]["qna"]
                    # # # # ) > 0:
                    # # # #     log_internal_event(f"[RCS] Refining [{task}] with {self.state.tasks[task]["dataset"]+self.state.tasks[task]["tips"]+self.state.tasks[task]["qna"]}.")
                    # # # #     merge = dspy.ChainOfThought("old_task, updates -> updated_task")
                    # # # #     merging = merge(old_task=task_payload.task, updates=self.build_examples(task_payload))
                    # # # #     log_internal_event(f"[RCS] Refined [{task}] is now [{merging.updated_task}]")
                    # # # #     task_payload.task = merging.updated_task      # override task's prompt
                    # # # #     # log_internal_event("[RCS] Consuming user tips and agent questions")
                    # # # #     self.state.tasks[task]["dataset"] = [] # consume examples
                    # # # #     self.state.tasks[task]["tips"] = []     # consume user tips
                    # # # #     self.state.tasks[task]["qna"] = []      # consume agent questions
                else:
                    # Case 2: create a new root task for unseen problem
                    # log_error(f"[RCS] Growing new root task: [{task}]")
                    task_payload = Task(
                        title=task,
                        task=task,
                        kind="root",
                        # dependencies=[],
                        # attach to previous root task to allow pivoting
                        # # # # dependencies=[] if previous_root_task is None else [previous_root_task],
                        ttl=60
                    )

                # root tasks have self as parent (to build info coherently)
                self.state.parent = task_payload
                self.state.current = task_payload
                # self.state.metrics.last_action_time = time.time()
                # self.state.tasks[self.state.parent.title]["trajectory"] = []  # reset trajectory
                if self.state.tasks[self.state.parent.title].get("report"):
                    del self.state.tasks[self.state.parent.title]["report"]       # reset report
                # Second, actually run the task via the recursive agents interface
                # exploration = await self.agents(
                #     subtasks=[task_payload]
                # )
                exploration = await self.plan(
                    # title=task_payload.title,
                    # task=task_payload.task,
                    # kind=task_payload.kind,
                    # ttl=task_payload.ttl
                    subtasks=[task_payload]
                )
                self.state.tasks[self.state.parent.title]["tier"] += 1

                # # # # if len(previous_root_tasks) > 0:
                # # # #     # Attach task to pivot for display purposes
                # # # #     FIX self.state.tasks[task]["dependencies"] = previous_root_tasks
                # # # #     INFO FLOW, TAP AND DRAG NODES, OR CLEAN SLATE AND NEW NODE

                # # # # # self.state.tasks[task]["trajectory"] = self.state.trajectory
                # # # # # Third, trigger a situation and wait for user feedback
                # # # # self.state.situation = {
                # # # #     "type": "review",
                # # # #     "trajectory": self.state.trajectory,
                # # # #     "task": task
                # # # # }
                # # # # log_internal_event(f"[SITUATION] {self.state.situation}")
                # # # # await self.state.event.wait()
                # # # # self.state.situation = {}      # clear situation so backend knows
                # # # # # # # # previous_root_tasks += [task]
                # # # # # Merge task, trajectory and review
                # # # # # # # # task = self.state.resolution
                # # # # if self.state.resolution is not None:
                # # # #     self.state.tasks[task]["tips"] += [self.state.resolution]
                # # # #     # Signal that task needs refinement
                # # # #     self.state.tasks[self.state.parent.title]["tier"] = 0
                # # # #     # task will retry with user's tips
                # # # # else:
                # # # #     # Increase task tier (number of satisfied users)
                # # # #     self.state.tasks[self.state.parent.title]["tier"] += 1
                # # # #     task = None             # signal to stop retrying the task
                # # # # self.state.event.clear()
                await self.state.tokens.put(None)  # signal end of CtxSeg loop
                await self.state.actions.put(None) # signal end of CtxSeg loop
                self.state.parent = None   # reset focus
                task = None

            # Finally, save memories to file
            if self.state.filepath:
                with open(self.state.filepath, 'w', encoding='utf-8') as f:
                    # f.write(json.dumps({"tasks": self.state.tasks, "qna": self.state.qna}, indent=4))
                    f.write(json.dumps({"tasks": self.state.tasks}, indent=4))
            log_internal_event(f"[RCS] Saved tasks to file {self.state.filepath}")

            # And return last report to caller
            return dspy.Prediction(report=exploration[0]["report"], dataset=exploration[0]["dataset"])
        except Exception as e:
            log_error(f"[RCS] Critical aforward error: {e}")
            self.state.error = f"RCS aforward is failing, this is most likely a bug: {e}"
            # all awake tasks to sleep
            for title in self.state.tasks.keys():
                if self.state.tasks[title]["state"] == "awake":
                    log_error(f"[RCS] Forcefully putting task [{title}] to sleep due to critical error")
                    self.state.tasks[title]["state"] = "failing"
            raise e
            # return dspy.Prediction(report="Agents crashed")

    # async def plan(self, title: str, task: str, kind: str, ttl: str):
    async def plan(self, subtasks: list[Task]):
        """
        Submit a plan to solve what you think are the most impending subtasks of the main task, with the highest possibly granularity.
        The plan will be carried out and a report will be returned.

        Plans can fail if the wording you provided is too complex or the underlying agent made some mistakes.
        In that case, think outside the box and attempt novel approaches through this same interface.
        """
        # Args:
        #     title: title of the part.
        #     task: instructions to perform the part.
        #     kind: kind of task.
        #     ttl: how long the output of this task should be valid, in minutes.
        # When previous subtasks yield new information, leverage this information when submitting the next subtask.
        # Example call:
        #     next_tool_args = {"subtask": {"title": "...", "task": "...", "kind": "..."}}
        # subtask = Task(
        #     title=title,
        #     task=task,
        #     kind="simple" if kind != "root" else kind,
        #     ttl=ttl
        # )
        self.state.error = None # clear errors
        outputs = []
        for subtask in subtasks:
            # Override non-root task type, for now
            if subtask.kind != "root":
                subtask.kind = "simple"

            update_action_metrics(state=self.state, action_count=1)
            log_internal_event(f"[AGENTS] Spawned with task: {subtask}")
            try:
                # After sanity checks, register current tasks as dependencies of parent task
                if subtask.kind != "root" and self.state.parent is not None:
                    if subtask.title not in self.state.tasks[self.state.parent.title]["dependencies"]:
                        log_internal_event(f"[{subtask.title}] becomes dependency of [{self.state.parent.title}]")
                        self.state.tasks[self.state.parent.title]["dependencies"] += [subtask.title]

                # This rebuilds context and runs each task
                # Ensure sane defaults for new task
                if not self.state.tasks.get(subtask.title):
                    self.state.tasks[subtask.title] = {
                        "dependencies": [],
                        # "tips": [],
                        # "dataset": [],
                        "dataset": [],
                        "trajectory": []
                    }
                self.state.tasks[subtask.title]["trajectory"] = []     # reset trajectory in any case

                # 0. Attempt a cache hit on previously reported root task dependencies
                if subtask.kind == "root" and subtask.title != self.state.parent.title and not self.is_task_expired(subtask.title):
                    log_internal_event(f"Cache hit for [{subtask.title}]")
                    # Update working memory index
                    self.awakened_list += [subtask.title]
                else:
                    # 1. Recursively refresh shared state for dependencies
                    if subtask.kind != "simple":
                        # Only non-simple tasks have meaningful dependencies
                        log_internal_event(f"[AGENT] Dependencies: {self.state.tasks[subtask.title]["dependencies"]}")
                        # Fill working memory with root dependencies
                        for dependency in self.state.tasks[subtask.title]["dependencies"]:
                            if self.state.tasks[dependency]["kind"] == "root":
                                await self.plan(
                                    subtasks=[
                                        Task(
                                            title=dependency,
                                            task=self.state.tasks[dependency]["task"],
                                            kind=self.state.tasks[dependency]["kind"],
                                            ttl=self.state.tasks[dependency]["ttl"],
                                        )
                                    ]
                                )

                    # 2. Route to module according to task's kind
                    if subtask.kind.lower() in ["simple"]:
                        module = OAgent(state=self.state, tools=self.external_tools, discovery=True)
                    else:
                        # agent capable of spawning other agents
                        # module = OAgent(state=self.state, tools=[dspy.Tool(self.plan), dspy.Tool(self.user)], discovery=False)
                        module = OAgent(state=self.state, tools=[dspy.Tool(self.plan)], discovery=False)
                        await self.state.actions.put({"task": subtask.title, "data": "Breaking down the task..."})
                    log_internal_event(f"Awakened list: {self.awakened_list}")

                    # 3. Build up info for RAG (includes working memory)
                    # info = self.build_tips(task) + self.build_working_memory(task)
                    info = self.build_working_memory(subtask)

                    # 4. Run task
                    log_internal_event(f"[RCS] Running task")
                    try:
                        # Wake up task
                        self.state.tasks[subtask.title] = self.state.tasks[subtask.title] | {
                            "kind": subtask.kind,
                            "old_task": subtask.task,
                            "task": subtask.task,
                            "ttl": subtask.ttl,
                            "state": "awake",
                            "trajectory": []    # reset trajectory
                        }

                        if subtask.kind in ["complex", "root"]:
                            # If task is not simple, sub-tasks can spawn, so we switch parent
                            previous = self.state.parent
                            self.state.parent = subtask       # switch parent

                        await self.state.actions.put({"task": subtask.title, "data": "Getting some context..."})
                        # Start the actual ReAct loop
                        execution = await self.recurse(
                            module=module,
                            task=subtask,
                            info=info
                        )
                        if subtask.kind in ["complex", "root"]:
                            # Restore focus to parent root task
                            log_internal_event(f"[RCS] Restoring parent from [{subtask}] to [{previous}]")
                            self.state.parent = previous   # restore previous focus

                        # 5. Update shared state and put task to sleep
                        log_internal_event(f"Putting [{subtask.title}] back to sleep.")
                        # self.state.discovered_tools = []    # clear list of discovered tools
                        self.state.tasks[subtask.title] = self.state.tasks[subtask.title] | {
                            "state": "sleeping",
                            "report": execution.final_answer,
                            "timestamp": datetime.datetime.now(datetime.UTC).isoformat()
                        }
                        # if self.is_task_expired(subtask.title):
                        #     # Update timestamp if cache expired
                        #     self.state.tasks[subtask.title]["timestamp"] = datetime.datetime.now(datetime.UTC).isoformat()

                        # Update working memory index
                        self.awakened_list += [subtask.title]

                        outputs += [
                            {"title": subtask.title} | self.state.tasks[subtask.title]
                        ]
                    except (dspy.LMError, dspy.AdapterParseError) as e:
                        log_error(f"[AGENTS] [{subtask}] ERROR: {e}")
                        self.state.tasks[subtask.title] = self.state.tasks[subtask.title] | {"state": "failing"}
            except Exception as e:
                log_error(f"[AGENTS] Critical error: {e}")
                self.state.error = f"Agents are failing, this is most likely a bug: {e}"
                raise e

        # Return reports in LLM-friendly format
        # log_internal_event(f"Returning task: {subtask}")
        # return [
        #     {"title": subtask.title} | self.state.tasks[subtask.title]
        # ]
        # return {"title": subtask.title} | self.state.tasks[subtask.title]
        log_internal_event(f"Returning task: {outputs}")
        return outputs

    async def recurse(self, module: dspy.Module, task: Task, info: list, retries: int = 3):
        """
        Run a dspy.module against a task with RAG info

        Return:
            a report on the task
        """
        prediction = dspy.Prediction(answer="Agent was unable to complete the task.")
        with dspy.utils.usage_tracker.track_usage() as usage_tracker:
            try:

                self.state.current = task

                # Pre self-learn
                self_learn(state=self.state, tasks=[self.state.current, self.state.parent])
                # for task in [self.state.current, self.state.parent]:
                #     dataset = list(set(self.state.tasks[task.title]["dataset"] + self.state.tasks[self.state.parent.title]["dataset"]))
                #     log_internal_event(f"[RECURSE] Updating task [{task.title}] with dataset {json.dumps(dataset, indent=4)}")
                #     merge = dspy.ChainOfThought("old_task, updates: list -> updated_task")
                #     merging = merge(
                #         old_task=task.task,
                #         # knowledge is propagated from parent
                #         updates=dataset
                #     )
                #     task.task = merging.updated_task
                #     self.state.tasks[task.title]["old_task"] = self.state.tasks[task.title]["task"]
                #     self.state.tasks[task.title]["task"] = merging.updated_task
                #     task.task = merging.updated_task

                log_payload = {"info": info, "task": task}
                log_internal_event(f"[RECURSE] {json.dumps(log_payload, indent=4, default=str)}")
                # Stream tokens to specified asyncio queue
                prediction = await stream_dspy_program(
                    state=self.state,
                    queues=[self.state.tokens],
                    module=module,
                    # task=task,
                    # task={"title": task.title, "task": task.task, "dependencies": task.dependencies},
                    # task={"title": task.title, "task": task.task},
                    # task=task.task,
                    task=task,
                    info=info,
                )
                # Propagate dataset for self-learning
                log_internal_event("[RECURSE] Propagating dataset.")
                self.state.tasks[self.state.current.title]["dataset"] += prediction.dataset
                self.state.tasks[self.state.parent.title]["dataset"] += prediction.dataset

                # Post self-learn
                self_learn(state=self.state, tasks=[self.state.current, self.state.parent])
                # for task in [self.state.current, self.state.parent]:
                #     log_internal_event(f"[RECURSE] Updating task [{task.title}]")
                #     merge = dspy.ChainOfThought("old_task, updates -> updated_task")
                #     merging = merge(old_task=task.task, updates=self.state.tasks[task.title]["dataset"])
                #     task.task = merging.updated_task
                #     self.state.tasks[task.title]["old_task"] = self.state.tasks[task.title]["task"]
                #     self.state.tasks[task.title]["task"] = merging.updated_task
                #     task.task = merging.updated_task


            except (dspy.LMError, dspy.AdapterParseError) as e:
                log_error(f"DSPy LM Error: {e}")
                dspy.inspect_history()
                # Retry a bunch of times (LLM backend might be flaky)
                if retries > 0:
                    await asyncio.sleep(3)
                    # Retry failing agents
                    prediction = await self.recurse(
                        module=module,
                        task=task,
                        # info=self.build_info(task.kind), # rebuild info after qna update
                        # info=self.build_tips(task.kind) + self.build_working_memory(task.kind), # rebuild info after qna update
                        info=self.build_working_memory(task), # rebuild working memory
                        retries=retries-1,
                    )
                # else:
                #     raise e         # raise it to self.agents
            # finally:
            #     log_internal_event(f"[RCS] Updating token count and returning answer for [{task.title}].")
            #     for model, usage in usage_tracker.get_total_tokens().items():
            #         self.state.metrics.prompt_tokens += usage.get("prompt_tokens", 0)
            #         self.state.metrics.completion_tokens += usage.get("completion_tokens", 0)
        
        self.state.tasks[task.title]["dataset"] += prediction.dataset
        return prediction

    # # # # async def user(self, questions: list[str]):
    # # # #     """
    # # # #     Escalate to the user, when the agent interface proves unable to complete the task.
    # # # #     """
    # # # #     update_action_metrics(state=self.state, action_count=1)
    # # # #     # Escalate to the user for guidance when unable to fully complete the task.
    # # # #     try:
    # # # #         answers = []
    # # # #         for question in questions:
    # # # #             # Trigger situation, await for user response
    # # # #             self.state.situation = {"type": "question", "parent": self.state.current.title, "question": question}
    # # # #             log_internal_event(f"[SITUATION] {json.dumps(self.state.situation, indent=4)}")
    # # # #             await self.state.event.wait()
    # # # #             self.state.situation = {}      # clear situation so backend knows
    # # # #             answer = self.state.resolution
    # # # #             self.state.event.clear()

    # # # #             # Update examples dataset
    # # # #             # self.state.qna[question] = {"kind": self.state.current.kind, "content": "User: "+answer}
    # # # #             # self.state.qna[question] = {"title": self.state.current.title, "content": "User: "+answer}
    # # # #             self.state.tasks[self.state.parent.title]["dataset"] += [{
    # # # #                 "question": question,
    # # # #                 "answer": "User: "+answer
    # # # #             }]
    # # # #             # Signal that task needs refinement
    # # # #             self.state.tasks[self.state.parent.title]["tier"] = 0
    # # # #             # log_internal_event(f"[RCS] {self.state.qna}")
    # # # #             log_internal_event(f"[RCS] Updated QnA for [{self.state.current.title}]: {self.state.tasks[self.state.parent.title]["dataset"]}")
    # # # #             answers += [{"question": question, "answer": answer}]
    # # # #     except Exception as e:
    # # # #         log_error(f"User error: {e}")
    # # # #         self.state.error = f"User escalation is failing, this is most likely a bug: {e}"
    # # # #         raise e
    # # # #     return answers

    def build_working_memory(self, task: Task):
        """Rebuild working memory for context"""
        log_internal_event(f"[RCS] Rebuilding working memory for RAG of task [{task.title}]")
        info = [{"current_time": datetime.datetime.now(datetime.UTC).isoformat()}]
        # info += [
        #     {
        #         # "trajectory": self.state.tasks[self.state.parent.title]["trajectory"],
        #         # "past_mistakes": [asdict(problem) for problem in self.state.sim],
        #         "working_memory": [
        #             {
        #                 "title": awakened,
        #                 "answer": self.state.tasks[awakened].get("report"),
        #             }
        #             for awakened in self.awakened_list
        #         ]
        #     }
        #     # | self.info
        # ]
        info += [
            {
                "goal": awakened,
                "output": self.state.tasks[awakened].get("report"),
            }
            for awakened in self.awakened_list
        ]
        log_internal_event(f"[RCS] Working memory: {json.dumps(info, indent=4)}")
        return info

    def is_task_expired(self, title: str):
        """Tell if a task is expired"""
        log_internal_event(f"[RCS] Expiration check for {title}")
        if self.state.tasks.get(title) and self.state.tasks[title].get("report") and self.state.tasks[title].get("timestamp"):
            # Determine expiration time of cached report
            expiration_time = (
                datetime.datetime.fromisoformat(self.state.tasks[title]["timestamp"]) +
                datetime.timedelta(minutes=self.state.tasks[title]["ttl"])
            )
            # If current date is not yet past expiration time, cache is valid and report generation is skipped for this turn
            if datetime.datetime.now(datetime.UTC) <= expiration_time:
                log_internal_event(f"[AGENTS] Cached [{title}] within TTL")
                return False
            else:
                log_internal_event(f"[AGENTS] Cached [{title}] TTL expired")
                return True
        else:
            return True

    # def chat(self):
    #     """
    #     Standard chat with DSPy
    #     """
    #     class QA(dspy.Signature):
    #         question: str = dspy.InputField()
    #         history: dspy.History = dspy.InputField()
    #         answer: str = dspy.OutputField()

    #     predict = dspy.Predict(QA)
    #     history = dspy.History(messages=[])
    #     while True:
    #         question = input("Type your question, end conversation by typing 'finish': ")
    #         if question == "finish":
    #             break
    #         outputs = predict(question=question, history=history)
    #         print(f"\n{outputs.answer}\n")
    #         history.messages.append({"question": question, **outputs})
