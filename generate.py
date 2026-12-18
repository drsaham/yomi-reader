import os
import json
import time
from datetime import datetime, timezone
from typing import List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import APIError


class Token(BaseModel):
    surface: str = Field(description="الكلمة أو علامة الترقيم كما تظهر في النص الياباني")
    reading: str = Field(description="قراءة الكانجي بالهيراغانا فقط، واتركها فارغة '' إذا كانت الكلمة بلا كانجي أو كانت علامة ترقيم")
    meaning: str = Field(description="المعنى بالعربية الفصحى المختصرة، أو '' لعلامات الترقيم")
    pos: str = Field(description="نوع الكلمة بالعربية مثل: اسم، فعل، صفة-i، صفة-na، أداة، ظرف، ضمير، ترقيم")
    note: str = Field(description="ملاحظة نحوية أو صرفية مختصرة جداً عند الحاجة، أو ''")


class Paragraph(BaseModel):
    tokens: List[Token]
    translation_ar: str = Field(description="ترجمة أدبية سليمة للفقرة كاملة بالعربية")


class DailyStory(BaseModel):
    title_ja: str = Field(description="عنوان القصة باليابانية")
    title_ar: str = Field(description="عنوان القصة بالعربية")
    level: str = Field(description="المستوى مثل N4-N3")
    genre: str = Field(description="النوع مثل: أدبي، تأملي، غموض هادئ، يوميات")
    paragraphs: List[Paragraph]


def get_previous_title() -> str:
    if os.path.exists("daily-story.json"):
        try:
            with open("daily-story.json", "r", encoding="utf-8") as f:
                old_data = json.load(f)
                return old_data.get("title_ja", "")
        except Exception:
            return ""
    return ""


def generate_with_retry(client, prompt, max_attempts=5):
    wait_seconds = [15, 30, 45, 60]
    for attempt in range(1, max_attempts + 1):
        try:
            return client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DailyStory,
                    temperature=0.9,
                ),
            )
        except APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_attempts:
                delay = wait_seconds[attempt - 1]
                print(f"Attempt {attempt} failed with HTTP {e.code}. Retrying in {delay}s...")
                time.sleep(delay)
            else:
                raise


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)
    prev_title = get_previous_title()

    avoid_clause = (
        f"تجنّب تكرار موضوع أو عنوان القصة السابقة: «{prev_title}»."
        if prev_title
        else ""
    )

    prompt = f"""
اكتب نصاً يابانياً أدبياً قصيراً جديداً وممتعاً للقراءة بمستوى N4-N3.
المتطلبات:
1. الطول: 3 فقرات قصيرة (إجمالي 6 إلى 9 جمل مترابطة).
2. الطابع: أدبي، هادئ، تأملي، أو ذو غموض أدبي لطيف (بدون قصص بوليسية أو تحقيقات).
3. {avoid_clause}
4. قسّم كل فقرة إلى وحدات لغوية (tokens) دقيقة ومناسبة للمتعلم (كلمات مستقلة وأدوات وعلامات ترقيم).
5. في حقل reading: ضع قراءة الهيراغانا للكانجي فقط. إذا كانت الكلمة مكتوبة بالهيراغانا أو الكاتاكانا فقط أو كانت علامة ترقيم (مثل 、 أو 。 أو 「 أو 」)، اجعل reading فارغاً "".
6. في حقل pos: استخدم "ترقيم" لعلامات الترقيم، واترك meaning و note فارغين لها.
7. قدّم ترجمة عربية فصيحة وسلسة لكل فقرة في translation_ar.
"""

    response = generate_with_retry(client, prompt)
    data = json.loads(response.text)
    data["date"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    with open("daily-story.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Updated daily-story.json successfully: {data.get('title_ja')} ({data['date']})")


if __name__ == "__main__":
    main()
