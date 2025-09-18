import os
import pandas as pd
import configparser
from typing import List
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain
from pydantic import BaseModel, Field
BaseModel.model_config = {"pydantic_version": 1}
from langchain.output_parsers import PydanticOutputParser

# -------- 结构化输出模型定义 --------
class FlowForecast(BaseModel):
    date: str = Field(description="预测日期，格式为 YYYY-MM-DD")
    q: float = Field(description="预测的径流量，单位 m³/s")

class ForecastResult(BaseModel):
    forecast: List[FlowForecast]

# -------- 配置加载 --------
def read_config(file_path, section='model'):
    config = configparser.ConfigParser()
    try:
        config.read(file_path, encoding='utf-8')
        return config[section]
    except (KeyError, FileNotFoundError) as e:
        print(f"读取配置文件出错: {e}")
        return {}

# -------- 历史数据格式化 --------
def format_history(df: pd.DataFrame) -> str:
    lines = [
        f"{row['date'].strftime('%Y-%m-%d')}: 降水量={row['drp']}mm, 径流量={row['q']}m³/s"
        for _, row in df.iterrows()
    ]
    return "\n".join(lines)

# -------- 构建 LangChain 链 --------
def build_chain(openai_api_key, openai_api_base, model_name) -> LLMChain:
    parser = PydanticOutputParser(pydantic_object=ForecastResult)

    prompt = PromptTemplate(
        template="""
            以下是某水文站过去30天的降水量（drp）和径流量（q）数据：
            {history}

            请你预测未来 {predict_days} 天的径流量（单位 m³/s）。
            请按照以下格式输出：
            {format_instructions}
        """,
        input_variables=["history", "predict_days"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    llm = ChatOpenAI(
        openai_api_key=openai_api_key,
        openai_api_base=openai_api_base,
        model=model_name,
        temperature=0
    )

    chain = prompt | llm | parser
    return chain

# -------- 数据准备 --------
def prepare_data(file_path: str) -> pd.DataFrame:
    df = pd.read_excel(file_path)
    df['tm'] = pd.to_datetime(df['tm'])
    df.set_index('tm', inplace=True)
    df = df.ffill().bfill()
    df_daily = df.resample('D').agg({'drp': 'sum', 'q': 'mean'})
    df_daily.reset_index(inplace=True)
    df_daily.columns = ['date', 'drp', 'q']
    return df_daily.tail(30)

# -------- 主程序入口 --------
if __name__ == "__main__":
    config = read_config('./config.ini')
    openai_api_key = config.get('OPENAI_API_KEY')
    openai_api_base = config.get('OPENAI_API_BASE')
    model_name = config.get('MODEL_NAME')

    os.environ["OPENAI_API_KEY"] = openai_api_key

    DATA_PATH = "./lstm_input/data.xlsx"
    PREDICT_DAYS = 3

    df = prepare_data(DATA_PATH)
    history_text = format_history(df)

    print("调用 LLM 模型预测未来径流量...")
    chain = build_chain(openai_api_key, openai_api_base, model_name)
    result = chain.invoke({"history": history_text, "predict_days": PREDICT_DAYS})

    print("\n--- 结构化结果 ---")
    for item in result.forecast:
        print(f"{item.date}: {item.q:.2f} m³/s")