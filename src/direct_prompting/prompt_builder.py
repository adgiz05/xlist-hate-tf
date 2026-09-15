import os
import yaml

from dataclasses import dataclass

@dataclass
class DirectPromptParams:
    few_shot: bool = True
    few_shot_rationale: bool = True
    """Whether each in-context exemplar shows a short rationale before its answer.

    With rationales the exemplars also demonstrate *how* to reason, so the model
    imitates that and the condition behaves as a light chain-of-thought prompt.
    Turning them off isolates the effect of the examples from the effect of the
    demonstrated reasoning.
    """

class PromptBuilder:
    def __init__(self, few_shot_path: str, prompts_path: str):
        self.few_shot = self.__load_yaml_file(few_shot_path)
        self.prompts = self.__load_yaml_file(prompts_path)

    def get_prompt_builder_fn(self, params: DirectPromptParams) -> callable:
        def prompt_builder_fn(text: str) -> dict[str, list[dict]]:
            system_message = self.prompts['system_prompt']

            # System prompt with question (and rationale)
            messages = [{"role": "system", "content": system_message}]

            if params.few_shot is True:
                for f in self.few_shot:
                    messages.append({
                        "role": "user",
                        "content": self.prompts["user_prompt"].format(text=f['text'])
                    })
                    answer = f"<a>{f['label']}</a>"
                    if params.few_shot_rationale is True:
                        answer = f"{f['rationale']}\n{answer}"
                    messages.append({"role": "assistant", "content": answer})

            # Actual text to classify
            messages.append({
                "role": "user",
                "content": self.prompts["user_prompt"].format(text=text)
            })

            return {"prompt": messages}

        return prompt_builder_fn

    def __load_yaml_file(self, yaml_path: str) -> dict:
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        return data
