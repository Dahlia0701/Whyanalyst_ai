import os
import json
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Dict, List, Union, Literal
from dotenv import load_dotenv

load_dotenv()

class FilterCondition(BaseModel):
    column: str = Field(description="The exact column name being filtered.")
    operator: Literal["=", ">", "<", ">=", "<=", "!="] = Field(description="The logical comparison operator.")
    value: Union[str, int, float] = Field(description="The single target filter value (e.g. 1989, 2000, or 'Electronics').")

# format of llm answer
class LLMResponseSchema(BaseModel):
    columns: List[str] = Field(description="List of column names from the dataset mentioned in the query.")
    actions: List[Literal['mean', 'sum', 'max', 'min', 'plot', 'why', 'predict']] = Field(description="Operations needed.")
    filters: List[FilterCondition] = Field(description="List of structural filter conditions extracted from the query.")
    plan: List[Literal['calculate_stats', 'visualization', 'explainable_ai', 'prediction']] = Field(description="The execution steps.")
    target_column: str = Field(
    description="Exact numeric prediction or explanation target, "
                "or an empty string if not required."
    ) 

    excluded_features: List[str] = Field(
    description="Exact dataset columns explicitly excluded "
                "from ML training by the user."
    )

    chart_type: Literal["auto", "bar"] = Field(
    description="Use bar for explicit bar chart requests, "
                "otherwise use auto."
    )


class LLMParser:
    def __init__(self, metadata: dict):
        self.metadata = metadata

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("CRITICAL ERROR: GEMINI_API_KEY is missing from your .env file!")

        self.client = genai.Client(api_key=api_key)

    def parse_query(self, query: str) -> dict:
        available_columns = list(self.metadata.get('columns', {}).keys())

        prompt = f"""
        You are the NLP engine for whyanalyst.ai.
        Convert the user query into a structured execution plan.

        Available Dataset Columns: {available_columns}

        Rules:
        1. Only use exact column names from the available dataset.
        2. Never invent a column.
        3. For prediction and explainable AI, identify the requested
           numeric outcome in target_column.
        4. For statistical queries, target_column can be empty.
        5. For a visualization, include both calculate_stats
           and visualization in the plan.
        6. For grouped bar charts, include an aggregation action.
           Default to sum for grouped totals when appropriate.
        7. Put explicitly excluded features in excluded_features.
        8. Use an empty list if no features are explicitly excluded.
        9. Use chart_type "bar" for a bar chart, otherwise "auto".

        User Query: "{query}"
        """

        # Generate raw JSON schema mapping from our Pydantic classes
        raw_schema = LLMResponseSchema.model_json_schema()
        
        # using recursion to wipe out all 'additionalProperties'
        def strip_additional_properties(schema_dict):
            if isinstance(schema_dict, dict):
                schema_dict.pop("additionalProperties", None)
                for key, val in schema_dict.items():
                    strip_additional_properties(val)
            elif isinstance(schema_dict, list):
                for item in schema_dict:
                    strip_additional_properties(item)

        strip_additional_properties(raw_schema)

        # Sending request to Gemini
        response = self.client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=raw_schema 
            )
        )

        if response.text is None:
            raise ValueError("Gemini returned an empty response.")
        
        parsed_json = LLMResponseSchema.model_validate_json(response.text).model_dump()
        parsed_json["original_query"] = query

        return parsed_json