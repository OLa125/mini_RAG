# ==========================
# 🤖 SmartChat by Ola Youssef (v3) - Persistent Memory
# ==========================

import streamlit as st
import json, os
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

# --- إعداد الصفحة ---
st.set_page_config(page_title="SmartChat - LangChain", page_icon="🤖", layout="centered")

st.title("🤖 SmartChat - Chatbot with Memory")
st.write("مرحبًا! أنا المساعد الذكي اللي اتدرب باستخدام **LangChain + Groq** 😎")

# --- إعداد ملف الذاكرة ---
MEMORY_FILE = "chat_memory.json"

# --- تحميل الذاكرة من ملف ---
def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return []
    return []

# --- حفظ الذاكرة إلى ملف ---
def save_memory(messages):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

# --- مسح الذاكرة ---
def clear_memory():
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)
    st.session_state.messages = []
    st.session_state.memory = ConversationBufferMemory(return_messages=True)
    st.session_state.conversation = None
    st.success("✅ تم مسح الذاكرة بنجاح!")
    st.experimental_rerun()

# --- تحميل المحادثة من الملف عند التشغيل ---
if "messages" not in st.session_state:
    st.session_state.messages = load_memory()

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)
if "conversation" not in st.session_state:
    st.session_state.conversation = None

# --- إدخال المفتاح ---
api_key = st.text_input("أدخلي مفتاح GROQ API Key:", type="password")

# --- زر مسح الذاكرة ---
if st.button("🧹 مسح الذاكرة"):
    clear_memory()

if api_key:
    try:
        # --- إعداد الـ Prompt ---
        template = """
        أنت مساعد ذكاء اصطناعي ودود جدًا، تتحدث اللغة العربية بطلاقة.
        تذكر دائمًا ما قاله المستخدم سابقًا، خاصة اسمه والمعلومات التي يشاركها.
        استخدم أسلوبًا لطيفًا وبسيطًا في الردود.
        إذا لم تعرف الإجابة، قل الحقيقة بصدق.

        المحادثة حتى الآن:
        {history}

        سؤال المستخدم:
        {input}

        رد المساعد:
        """
        prompt = PromptTemplate(input_variables=["history", "input"], template=template)

        # --- إنشاء النموذج ---
        llm = ChatGroq(api_key=api_key, model_name="llama-3.1-8b-instant")

        # --- إنشاء المحادثة ---
        if st.session_state.conversation is None:
            st.session_state.conversation = ConversationChain(
                llm=llm,
                memory=st.session_state.memory,
                verbose=False,
                prompt=prompt
            )

        # --- عرض المحادثة السابقة ---
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.chat_message("user").markdown(f"**أنت:** {msg['content']}")
            else:
                st.chat_message("assistant").markdown(f"**🤖 المساعد:** {msg['content']}")

        # --- إدخال الرسالة الجديدة ---
        user_input = st.chat_input("🗣️ اكتبي رسالتك هنا...")

        if user_input:
            # أضف رسالة المستخدم
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.chat_message("user").markdown(f"**أنت:** {user_input}")

            # احصل على رد المساعد
            response = st.session_state.conversation.run(user_input)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.chat_message("assistant").markdown(f"**🤖 المساعد:** {response}")

            # حفظ التحديث في ملف الذاكرة
            save_memory(st.session_state.messages)

    except Exception as e:
        st.error(f"حدث خطأ: {e}")

else:
    st.info("من فضلك أدخلي مفتاح الـ API أولاً.")
