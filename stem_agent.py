import os
import json
import traceback
from typing import List, Dict, Optional
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables (e.g., OPENAI_API_KEY)
load_dotenv()

class StemAgent:
    def __init__(self, task_domain: str, max_iterations: int = 5):
        self.task_domain = task_domain
        self.max_iterations = max_iterations
        # Automatically loads OPENAI_API_KEY from the environment variables
        self.client = OpenAI()
        self.evaluation_metrics = []

    def _generate_prompt(self, previous_code: Optional[str] = None, error_feedback: Optional[str] = None) -> str:
        prompt = f"""
You are a Stem Agent. Your goal is to write a Python script for the following task domain:
"{self.task_domain}"

Requirements:
- You must write a function named `extract_data(url)` that takes a single string URL as input and returns a string of the extracted data.
- The code might need standard libraries like `re`, `json`, `urllib`, or external libraries like `requests` and `bs4`. Assume these are available in the local environment.
- You MUST return ONLY valid JSON with no markdown wrapping or additional text.
- The JSON object must have exactly two keys:
  "system_prompt": A string explaining your reasoning or instructions for this attempt.
  "python_tools": A string containing the raw Python code implementation of `extract_data(url)`.

"""
        if previous_code and error_feedback:
            prompt += f"""
PREVIOUS ATTEMPT FAILED. 
Here was the code you wrote:
```python
{previous_code}
```

And here is the error traceback or logical failure that was produced when your code ran:
```text
{error_feedback}
```

Analyze the error (e.g., missing inputs, HTTP 403, bad DOM parsing, invalid logic).
Pay close attention to what the expected string was in the ValueError! Your updated code MUST correctly return that expected string. Do not over-filter or use too strict of keywords that would accidentally exclude the expected target string.
Adjust your code to fix the issue. Make sure to return valid JSON!
"""
        else:
            prompt += "This is your first attempt. Good luck!"
            
        return prompt

    def evolve(self, training_data: List[Dict[str, str]]) -> str:
        """
        The evolution loop.
        training_data is a list of dicts: [{"url": "...", "expected": "..."}]
        """
        print(f"Starting evolution for task: {self.task_domain}")
        
        previous_code = None
        error_feedback = None

        for iteration in range(1, self.max_iterations + 1):
            print(f"\n========================================")
            print(f"[Generation {iteration}]")
            print(f"========================================")

            # 1. Generate
            prompt = self._generate_prompt(previous_code, error_feedback)
            
            try:
                # Force the model to reply with JSON
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}
                )
                
                raw_content = response.choices[0].message.content
                data = json.loads(raw_content)
                
                system_prompt = data.get("system_prompt", "No prompt provided.")
                python_tools = data.get("python_tools", "")
                
                print(f"[Agent Thoughts]: {system_prompt}")
                print(f"[Agent Code generated]:\n{python_tools}\n")
                
                previous_code = python_tools # save the code to test and potentially feedback

            except Exception as e:
                error_feedback = f"Failed to generate or parse JSON from LLM: {traceback.format_exc()}"
                print(f"[Execution Error]: {error_feedback}")
                print("[Mutation]: Will feedback generation error to the agent.")
                self.evaluation_metrics.append({"generation": iteration, "passed": 0, "total": len(training_data), "error": "Prompt/JSON Parse Error"})
                continue

            # 2. Compile & Test
            local_env = {}
            passed_count = 0
            try:
                print(f"[Compiling code...]")
                # Compile the python code emitted by the LLM
                exec(python_tools, local_env, local_env)
                
                if 'extract_data' not in local_env:
                    raise NameError("The agent's code did not define a function named 'extract_data'.")
                
                extract_data_func = local_env['extract_data']
                
                # Test against training data
                all_passed = True
                for item in training_data:
                    url = item["url"]
                    expected = item["expected"]
                    print(f"  Testing URL: {url} | Expected target block: '{expected}'")
                    
                    actual = extract_data_func(url)
                    
                    # Validate that the expected string is present in the extracted returned string
                    if expected not in str(actual):
                        raise ValueError(f"Logical Error on '{url}': Expected to find '{expected}' but function returned:\n{actual}")
                    else:
                        print(f"  -> SUCCESS! Found '{expected}'.")
                        passed_count += 1
                
                # 4. Specialize
                if passed_count == len(training_data):
                    self.evaluation_metrics.append({"generation": iteration, "passed": passed_count, "total": len(training_data), "error": "None - Specialized Data Extraction Success"})
                    print(f"\n>> Evolution completed successfully after {iteration} iterations! <<")
                    print("Agent is now specialized for this domain.")
                    return python_tools

            except Exception as e:
                # 3. Mutate (Feedback)
                error_feedback = f"Execution/Logic Error:\n{traceback.format_exc()}"
                print(f"[Execution Error]: The code raised an exception or failed testing.")
                print(f"\n{error_feedback}\n")
                print("[Mutation]: Capturing error string to feed back in the next LLM iteration.")
                # We extract a short summary of the Error from traceback for the table
                short_err = str(e).split('\n')[0][:50]
                self.evaluation_metrics.append({"generation": iteration, "passed": passed_count, "total": len(training_data), "error": f"{type(e).__name__}: {short_err}"})
        
        print("\n[Failure] Max iterations reached but agent failed to specialize.")
        return previous_code

    def print_evaluation_report(self):
        print("\n" + "="*50)
        print(" STE MAGENT EVALUATION REPORT ")
        print("="*50)
        print(f"{'Generation':<12} | {'Success Rate':<15} | {'Failure Reason (If Any)'}")
        print("-" * 50)
        for metric in self.evaluation_metrics:
            success = f"{metric['passed']} / {metric['total']}"
            print(f"{metric['generation']:<12} | {success:<15} | {metric['error']}")
        print("="*50 + "\n")

if __name__ == "__main__":
    print("Welcome to the Stem Agent setup.")
    print("Initializing...")
    
    # We set up a training data set containing a corporate URL and its target expected email.
    training_data = [
        {
            "url": "https://apache.org/foundation/contact.html",
            "expected": "press@apache.org"
        },
        {
             "url": "https://www.eff.org/about/contact",
             "expected": "press@eff.org"
        }
    ]

    # Instantiate the agent to extract the primary contact email from a URL.
    agent = StemAgent(
        task_domain="Extract the general 'Press and Media' or general 'Sales' contact email address from a given corporate URL. Do not return webmaster or specific team emails.",
        max_iterations=5
    )

    try:
         # Try to execute the evolution loop. 
         final_code = agent.evolve(training_data)
         agent.print_evaluation_report()
         
         if final_code:
             print("\n--- FINAL OPTIMIZED AGENT CODE ---")
             print(final_code)
    except Exception as e:
         print("Agent loop died due to general exception (e.g. OpenAI disconnected, missing API key):")
         print(e)
