"""
phrases.py
----------
The exact words the agent speaks at every fixed step, in English, Arabic, Malayalam and Tamil.

The FSM picks the line (`HospitalFSM._speech`) and agent.py speaks it as it is,
without asking the LLM to word it. That saves one LLM call on most turns and
keeps the wording the same on every call. Steps that need judgement (choosing a
clinic, explaining that a doctor was not found) have no line here: there the
LLM still words the reply from the CURRENT STEP block.

Keep the first sentence of a line short: speech starts once the first sentence
is ready. All languages must say the same thing.

Malayalam and Tamil lines put names, clinics and times after a label ("ഡോക്ടർ: ...") because those
languages would otherwise need word endings on names that come from the hospital system.
"""

from __future__ import annotations

from typing import Any, Optional

from config import Language

_EN, _AR, _ML, _TA = Language.ENGLISH, Language.ARABIC, Language.MALAYALAM, Language.TAMIL

PHRASES: dict[str, dict[Language, str]] = {
    # ------------------------------------------------------------- questions
    "ask_intent": {
        _EN: "Would you like to book, reschedule or cancel an appointment?",
        _AR: "تبغى تحجز موعد، أو تغيّر موعد، أو تلغي موعد؟",
        _ML: "അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്യണോ, സമയം മാറ്റണോ, അതോ റദ്ദാക്കണോ?",
        _TA: "அப்பாயிண்ட்மெண்ட் புக் செய்யணுமா, நேரம் மாற்றணுமா, இல்லை ரத்து செய்யணுமா?",
    },
    "ask_for_whom": {
        _EN: "Of course, I can help you with that. Is the appointment for you, or for someone else, "
             "like a family member?",
        _AR: "أكيد، أقدر أساعدك. الموعد لك، أو لشخص ثاني، مثل أحد من العائلة؟",
        _ML: "തീർച്ചയായും, ഞാൻ സഹായിക്കാം. അപ്പോയിന്റ്മെന്റ് നിങ്ങൾക്കാണോ, അതോ കുടുംബാംഗത്തെപ്പോലെ മറ്റൊരാൾക്കാണോ?",
        _TA: "கண்டிப்பாக, நான் உதவுகிறேன். அப்பாயிண்ட்மெண்ட் உங்களுக்கா, அல்லது குடும்பத்தினர் போன்ற வேறு "
             "ஒருவருக்கா?",
    },
    "ask_for_whom_again": {
        _EN: "Is the appointment for you, or for someone else?",
        _AR: "الموعد لك، أو لشخص ثاني؟",
        _ML: "അപ്പോയിന്റ്മെന്റ് നിങ്ങൾക്കാണോ, അതോ മറ്റൊരാൾക്കാണോ?",
        _TA: "அப்பாயிண்ட்மெண்ட் உங்களுக்கா, அல்லது வேறு ஒருவருக்கா?",
    },
    "ask_visited": {
        _EN: "Have you visited us before?",
        _AR: "هل سبق وزرتنا من قبل؟",
        _ML: "നിങ്ങൾ മുമ്പ് ഇവിടെ വന്നിട്ടുണ്ടോ?",
        _TA: "நீங்கள் இதற்கு முன் இங்கே வந்திருக்கிறீர்களா?",
    },
    "ask_visited_patient": {
        _EN: "Has the patient visited us before?",
        _AR: "هل سبق للمريض زيارتنا من قبل؟",
        _ML: "രോഗി മുമ്പ് ഇവിടെ വന്നിട്ടുണ്ടോ?",
        _TA: "நோயாளி இதற்கு முன் இங்கே வந்திருக்கிறாரா?",
    },
    "ask_id": {
        _EN: "Please tell me your 10-digit National ID, Iqama or Border number. You can also type it on "
             "the keypad.",
        _AR: "عطني رقم الهوية أو الإقامة أو رقم الحدود، عشرة أرقام. وتقدر تكتبه على لوحة المفاتيح.",
        _ML: "നിങ്ങളുടെ പത്ത് അക്കമുള്ള നാഷണൽ ഐഡി, ഇഖാമ, അല്ലെങ്കിൽ ബോർഡർ നമ്പർ പറയൂ. കീപാഡിൽ ടൈപ്പ് "
             "ചെയ്യുകയും ചെയ്യാം.",
        _TA: "உங்கள் பத்து இலக்க நேஷனல் ஐடி, இக்காமா அல்லது பார்டர் நம்பரைச் சொல்லுங்கள். கீபேடில் டைப் "
             "செய்யவும் செய்யலாம்.",
    },
    "ask_id_patient": {
        _EN: "Please tell me the patient's 10-digit National ID, Iqama or Border number. You can also type "
             "it on the keypad.",
        _AR: "عطني رقم هوية المريض أو إقامته أو رقم الحدود، عشرة أرقام. وتقدر تكتبه على لوحة المفاتيح.",
        _ML: "രോഗിയുടെ പത്ത് അക്കമുള്ള നാഷണൽ ഐഡി, ഇഖാമ, അല്ലെങ്കിൽ ബോർഡർ നമ്പർ പറയൂ. കീപാഡിൽ ടൈപ്പ് ചെയ്യുകയും "
             "ചെയ്യാം.",
        _TA: "நோயாளியின் பத்து இலக்க நேஷனல் ஐடி, இக்காமா அல்லது பார்டர் நம்பரைச் சொல்லுங்கள். கீபேடில் டைப் "
             "செய்யவும் செய்யலாம்.",
    },
    "ask_dob": {
        _EN: "Could you tell me your date of birth, please?",
        _AR: "ممكن تعطيني تاريخ ميلادك؟",
        _ML: "നിങ്ങളുടെ ജനനത്തീയതി പറയാമോ?",
        _TA: "உங்கள் பிறந்த தேதியைச் சொல்ல முடியுமா?",
    },
    "ask_dob_patient": {
        _EN: "Could you tell me the patient's date of birth, please?",
        _AR: "ممكن تعطيني تاريخ ميلاد المريض؟",
        _ML: "രോഗിയുടെ ജനനത്തീയതി പറയാമോ?",
        _TA: "நோயாளியின் பிறந்த தேதியைச் சொல்ல முடியுமா?",
    },
    "ask_consent": {
        _EN: "Welcome, we're glad you chose us. I'll open a new file for you, which only takes a minute. "
             "Do I have your verbal consent, under the Saudi Personal Data Protection Law, to create a "
             "medical file using your name, date of birth, ID number and mobile number?",
        _AR: "أهلاً وسهلاً، سعداء باختيارك لنا. بفتح لك ملف جديد، وما ياخذ إلا دقيقة. هل توافق، حسب نظام "
             "حماية البيانات الشخصية السعودي، على إنشاء ملف طبي باستخدام اسمك وتاريخ ميلادك ورقم هويتك "
             "ورقم جوالك؟",
        _ML: "സ്വാഗതം, ഞങ്ങളെ തിരഞ്ഞെടുത്തതിൽ സന്തോഷം. നിങ്ങൾക്കായി ഒരു പുതിയ ഫയൽ തുറക്കാം, ഒരു മിനിറ്റ് മതി. "
             "സൗദി വ്യക്തിഗത വിവര സംരക്ഷണ നിയമപ്രകാരം, നിങ്ങളുടെ പേര്, ജനനത്തീയതി, ഐഡി നമ്പർ, മൊബൈൽ നമ്പർ "
             "എന്നിവ ഉപയോഗിച്ച് മെഡിക്കൽ ഫയൽ തുറക്കാൻ നിങ്ങൾക്ക് സമ്മതമാണോ?",
        _TA: "வரவேற்கிறோம், எங்களைத் தேர்ந்தெடுத்ததில் மகிழ்ச்சி. உங்களுக்காக ஒரு புதிய ஃபைல் திறக்கிறேன், ஒரு "
             "நிமிடம் போதும். சவுதி தனிநபர் தரவு பாதுகாப்புச் சட்டத்தின்படி, உங்கள் பெயர், பிறந்த தேதி, ஐடி "
             "நம்பர், மொபைல் நம்பர் ஆகியவற்றைப் பயன்படுத்தி மருத்துவ ஃபைல் திறக்க உங்களுக்குச் சம்மதமா?",
    },
    "ask_consent_patient": {
        _EN: "Welcome, we're glad you chose us. I'll open a new file for the patient, which only takes a "
             "minute. Do I have your verbal consent, under the Saudi Personal Data Protection Law, to "
             "create a medical file using the patient's name, date of birth, ID number and mobile number?",
        _AR: "أهلاً وسهلاً، سعداء باختيارك لنا. بفتح ملف جديد للمريض، وما ياخذ إلا دقيقة. هل توافق، حسب "
             "نظام حماية البيانات الشخصية السعودي، على إنشاء ملف طبي باستخدام اسم المريض وتاريخ ميلاده "
             "ورقم هويته ورقم الجوال؟",
        _ML: "സ്വാഗതം, ഞങ്ങളെ തിരഞ്ഞെടുത്തതിൽ സന്തോഷം. രോഗിക്കായി ഒരു പുതിയ ഫയൽ തുറക്കാം, ഒരു മിനിറ്റ് മതി. "
             "സൗദി വ്യക്തിഗത വിവര സംരക്ഷണ നിയമപ്രകാരം, രോഗിയുടെ പേര്, ജനനത്തീയതി, ഐഡി നമ്പർ, മൊബൈൽ നമ്പർ "
             "എന്നിവ ഉപയോഗിച്ച് മെഡിക്കൽ ഫയൽ തുറക്കാൻ നിങ്ങൾക്ക് സമ്മതമാണോ?",
        _TA: "வரவேற்கிறோம், எங்களைத் தேர்ந்தெடுத்ததில் மகிழ்ச்சி. நோயாளிக்காக ஒரு புதிய ஃபைல் திறக்கிறேன், ஒரு "
             "நிமிடம் போதும். சவுதி தனிநபர் தரவு பாதுகாப்புச் சட்டத்தின்படி, நோயாளியின் பெயர், பிறந்த தேதி, "
             "ஐடி நம்பர், மொபைல் நம்பர் ஆகியவற்றைப் பயன்படுத்தி மருத்துவ ஃபைல் திறக்க உங்களுக்குச் சம்மதமா?",
    },
    "ask_consent_again": {
        _EN: "Do I have your consent to create the medical file? Please say yes or no.",
        _AR: "هل توافق على إنشاء الملف الطبي؟ قل نعم أو لا.",
        _ML: "മെഡിക്കൽ ഫയൽ തുറക്കാൻ നിങ്ങൾക്ക് സമ്മതമാണോ? അതെ അല്ലെങ്കിൽ ഇല്ല എന്ന് പറയൂ.",
        _TA: "மருத்துவ ஃபைல் திறக்க உங்களுக்குச் சம்மதமா? ஆம் அல்லது இல்லை என்று சொல்லுங்கள்.",
    },
    "ask_name": {
        _EN: "What is your full name, please?",
        _AR: "ممكن تعطيني اسمك الكامل؟",
        _ML: "നിങ്ങളുടെ മുഴുവൻ പേര് പറയാമോ?",
        _TA: "உங்கள் முழுப் பெயரைச் சொல்ல முடியுமா?",
    },
    "ask_name_patient": {
        _EN: "What is the patient's full name, please?",
        _AR: "ممكن تعطيني اسم المريض الكامل؟",
        _ML: "രോഗിയുടെ മുഴുവൻ പേര് പറയാമോ?",
        _TA: "நோயாளியின் முழுப் பெயரைச் சொல்ல முடியுமா?",
    },
    "ask_mobile": {
        _EN: "Which Saudi mobile number can we use for SMS messages?",
        _AR: "وش رقم الجوال السعودي اللي نرسل عليه الرسائل النصية؟",
        _ML: "എസ് എം എസ് അയക്കാൻ ഏത് സൗദി മൊബൈൽ നമ്പർ ഉപയോഗിക്കാം?",
        _TA: "எஸ் எம் எஸ் அனுப்ப எந்த சவுதி மொபைல் நம்பரைப் பயன்படுத்தலாம்?",
    },
    "ask_mobile_correct": {
        _EN: "I have the mobile number as {mobile}. Is that correct?",
        _AR: "رقم الجوال {mobile}. صحيح؟",
        _ML: "മൊബൈൽ നമ്പർ {mobile}. ശരിയാണോ?",
        _TA: "மொபைல் நம்பர் {mobile}. சரியா?",
    },
    "ask_otp": {
        _EN: "Please read out the {length}-digit code, or type it on the keypad.",
        _AR: "اقرأ لي الرمز المكوّن من {length} أرقام، أو اكتبه على لوحة المفاتيح.",
        _ML: "{length} അക്കമുള്ള കോഡ് വായിക്കൂ, അല്ലെങ്കിൽ കീപാഡിൽ ടൈപ്പ് ചെയ്യൂ.",
        _TA: "{length} இலக்கக் குறியீட்டைப் படியுங்கள், அல்லது கீபேடில் டைப் செய்யுங்கள்.",
    },
    "ask_severe": {
        _EN: "Do you have any trouble breathing, chest pain, or anything that feels severe right now?",
        _AR: "هل عندك صعوبة في التنفس، أو ألم في الصدر، أو أي شي تحس إنه شديد الحين؟",
        _ML: "ഇപ്പോൾ നിങ്ങൾക്ക് ശ്വാസതടസ്സമോ, നെഞ്ചുവേദനയോ, അല്ലെങ്കിൽ കഠിനമായ മറ്റെന്തെങ്കിലും ബുദ്ധിമുട്ടോ "
             "ഉണ്ടോ?",
        _TA: "இப்போது உங்களுக்கு மூச்சுத் திணறலோ, நெஞ்சு வலியோ, அல்லது வேறு ஏதாவது கடுமையான பிரச்சனையோ இருக்கிறதா?",
    },
    "ask_severe_patient": {
        _EN: "Does the patient have any trouble breathing, chest pain, or anything that feels severe right now?",
        _AR: "هل عند المريض صعوبة في التنفس، أو ألم في الصدر، أو أي شي شديد الحين؟",
        _ML: "ഇപ്പോൾ രോഗിക്ക് ശ്വാസതടസ്സമോ, നെഞ്ചുവേദനയോ, അല്ലെങ്കിൽ കഠിനമായ മറ്റെന്തെങ്കിലും ബുദ്ധിമുട്ടോ ഉണ്ടോ?",
        _TA: "இப்போது நோயாளிக்கு மூச்சுத் திணறலோ, நெஞ்சு வலியோ, அல்லது வேறு ஏதாவது கடுமையான பிரச்சனையோ இருக்கிறதா?",
    },
    "ask_which_slot": {
        _EN: "I have {options}. Which one do you prefer?",
        _AR: "عندي {options}. أي موعد يناسبك؟",
        _ML: "ഈ സമയങ്ങളുണ്ട്: {options}. ഏതാണ് നിങ്ങൾക്ക് സൗകര്യം?",
        _TA: "இந்த நேரங்கள் உள்ளன: {options}. எது உங்களுக்கு வசதி?",
    },
    "ask_one_slot": {
        _EN: "I have {options}. Does that suit you?",
        _AR: "عندي {options}. يناسبك؟",
        _ML: "ഈ സമയമുണ്ട്: {options}. ഇത് സൗകര്യമാണോ?",
        _TA: "இந்த நேரம் உள்ளது: {options}. இது உங்களுக்கு வசதியா?",
    },
    "ask_book": {
        _EN: "Let me confirm. The appointment is for {patient}, with {doctor} in the {clinic}, on {when}. "
             "{payment} Shall I book it?",
        _AR: "خلني أتأكد معك. الموعد باسم {patient}، مع {doctor} في {clinic}، يوم {when}. {payment} أأكد الحجز؟",
        _ML: "ഞാനൊന്ന് ഉറപ്പാക്കട്ടെ. രോഗിയുടെ പേര്: {patient}. ഡോക്ടർ: {doctor}. ക്ലിനിക്ക്: {clinic}. സമയം: "
             "{when}. {payment} ബുക്ക് ചെയ്യട്ടെ?",
        _TA: "ஒருமுறை உறுதி செய்கிறேன். நோயாளியின் பெயர்: {patient}. டாக்டர்: {doctor}. கிளினிக்: {clinic}. "
             "நேரம்: {when}. {payment} புக் செய்யட்டுமா?",
    },
    "ask_move": {
        _EN: "Let me confirm. I'll move the appointment from {old} to {new}, with {doctor}. {payment} "
             "Shall I move it?",
        _AR: "خلني أتأكد معك. بنقل الموعد من يوم {old} إلى يوم {new}، مع {doctor}. {payment} أأكد التغيير؟",
        _ML: "ഞാനൊന്ന് ഉറപ്പാക്കട്ടെ. പഴയ സമയം: {old}. പുതിയ സമയം: {new}. ഡോക്ടർ: {doctor}. {payment} സമയം "
             "മാറ്റട്ടെ?",
        _TA: "ஒருமுறை உறுதி செய்கிறேன். பழைய நேரம்: {old}. புதிய நேரம்: {new}. டாக்டர்: {doctor}. {payment} "
             "நேரத்தை மாற்றட்டுமா?",
    },
    "ask_cancel": {
        _EN: "Let me confirm. You'd like to cancel the appointment with {who}, on {when}. Shall I cancel it?",
        _AR: "خلني أتأكد معك. تبغى تلغي الموعد مع {who}، يوم {when}. ألغيه؟",
        _ML: "ഞാനൊന്ന് ഉറപ്പാക്കട്ടെ. റദ്ദാക്കേണ്ട അപ്പോയിന്റ്മെന്റ്: {who}, {when}. ഇത് റദ്ദാക്കട്ടെ?",
        _TA: "ஒருமுறை உறுதி செய்கிறேன். ரத்து செய்ய வேண்டிய அப்பாயிண்ட்மெண்ட்: {who}, {when}. இதை ரத்து "
             "செய்யட்டுமா?",
    },
    "ask_which_appointment": {
        _EN: "I can see these appointments: {appointments}. Which one do you mean?",
        _AR: "عندك هذي المواعيد: {appointments}. أي موعد تقصد؟",
        _ML: "ഈ അപ്പോയിന്റ്മെന്റുകൾ കാണുന്നു: {appointments}. ഏതാണ് നിങ്ങൾ ഉദ്ദേശിക്കുന്നത്?",
        _TA: "இந்த அப்பாயிண்ட்மெண்ட்கள் உள்ளன: {appointments}. எதைச் சொல்கிறீர்கள்?",
    },
    "ask_new_time": {
        _EN: "Which day or time of day would you like instead?",
        _AR: "أي يوم أو أي وقت يناسبك بداله؟",
        _ML: "പകരം ഏത് ദിവസമോ സമയമോ ആണ് വേണ്ടത്?",
        _TA: "அதற்குப் பதிலாக எந்த நாள் அல்லது எந்த நேரம் வேண்டும்?",
    },
    "ask_move_instead": {
        _EN: "Before I cancel it, would you like to move it to another time instead?",
        _AR: "قبل ما ألغيه، تبغى أنقله لوقت ثاني بدل الإلغاء؟",
        _ML: "റദ്ദാക്കുന്നതിന് മുമ്പ്, പകരം മറ്റൊരു സമയത്തേക്ക് മാറ്റണോ?",
        _TA: "ரத்து செய்வதற்கு முன், அதற்குப் பதிலாக வேறு நேரத்துக்கு மாற்ற வேண்டுமா?",
    },
    "ask_whatsapp": {
        _EN: "May I send the confirmation and a reminder to your WhatsApp?",
        _AR: "تسمح لي أرسل لك التأكيد وتذكير بالموعد على الواتساب؟",
        _ML: "സ്ഥിരീകരണവും ഓർമ്മപ്പെടുത്തലും നിങ്ങളുടെ വാട്സാപ്പിലേക്ക് അയക്കട്ടെ?",
        _TA: "உறுதிப்படுத்தலையும் நினைவூட்டலையும் உங்கள் வாட்ஸ்அப்புக்கு அனுப்பட்டுமா?",
    },
    "ask_whatsapp_patient": {
        _EN: "May I send the confirmation and a reminder by WhatsApp to the mobile number on the patient's file?",
        _AR: "تسمح لي أرسل التأكيد وتذكير بالموعد بالواتساب على رقم الجوال المسجل في ملف المريض؟",
        _ML: "സ്ഥിരീകരണവും ഓർമ്മപ്പെടുത്തലും രോഗിയുടെ ഫയലിലുള്ള മൊബൈൽ നമ്പറിലേക്ക് വാട്സാപ്പ് വഴി അയക്കട്ടെ?",
        _TA: "உறுதிப்படுத்தலையும் நினைவூட்டலையும் நோயாளியின் ஃபைலில் உள்ள மொபைல் நம்பருக்கு வாட்ஸ்அப்பில் "
             "அனுப்பட்டுமா?",
    },
    "ask_anything_else": {
        _EN: "Is there anything else I can help you with today?",
        _AR: "فيه شي ثاني أقدر أساعدك فيه اليوم؟",
        _ML: "ഇന്ന് മറ്റെന്തെങ്കിലും സഹായം വേണോ?",
        _TA: "இன்று வேறு ஏதாவது உதவி வேண்டுமா?",
    },

    # ---------------------------------------------------------- asked again
    "type_id": {
        _EN: "Please type the 10-digit ID number on your phone keypad.",
        _AR: "لو سمحت اكتب رقم الهوية، عشرة أرقام، على لوحة مفاتيح الجوال.",
        _ML: "പത്ത് അക്കമുള്ള ഐഡി നമ്പർ ഫോണിന്റെ കീപാഡിൽ ടൈപ്പ് ചെയ്യൂ.",
        _TA: "பத்து இலக்க ஐடி நம்பரை உங்கள் போன் கீபேடில் டைப் செய்யுங்கள்.",
    },
    "repeat_id": {
        _EN: "Please say it again slowly, or type it on the keypad.",
        _AR: "لو سمحت قله مرة ثانية ببطء، أو اكتبه على لوحة المفاتيح.",
        _ML: "ദയവായി പതുക്കെ ഒന്നുകൂടി പറയൂ, അല്ലെങ്കിൽ കീപാഡിൽ ടൈപ്പ് ചെയ്യൂ.",
        _TA: "தயவுசெய்து மெதுவாக மறுபடியும் சொல்லுங்கள், அல்லது கீபேடில் டைப் செய்யுங்கள்.",
    },
    "repeat_id_last": {
        _EN: "Please say it slowly, three digits at a time, or type it on the keypad.",
        _AR: "لو سمحت قله ببطء، ثلاثة أرقام كل مرة، أو اكتبه على لوحة المفاتيح.",
        _ML: "ദയവായി മൂന്ന് അക്കങ്ങൾ വീതം പതുക്കെ പറയൂ, അല്ലെങ്കിൽ കീപാഡിൽ ടൈപ്പ് ചെയ്യൂ.",
        _TA: "தயவுசெய்து மூன்று மூன்று இலக்கங்களாக மெதுவாகச் சொல்லுங்கள், அல்லது கீபேடில் டைப் செய்யுங்கள்.",
    },
    "repeat_mobile": {
        _EN: "Please say the mobile number again.",
        _AR: "لو سمحت قل رقم الجوال مرة ثانية.",
        _ML: "മൊബൈൽ നമ്പർ ഒന്നുകൂടി പറയൂ.",
        _TA: "மொபைல் நம்பரை மறுபடியும் சொல்லுங்கள்.",
    },
    "type_mobile": {
        _EN: "Please type the 10-digit mobile number on your phone keypad.",
        _AR: "لو سمحت اكتب رقم الجوال، عشرة أرقام، على لوحة المفاتيح.",
        _ML: "പത്ത് അക്കമുള്ള മൊബൈൽ നമ്പർ ഫോണിന്റെ കീപാഡിൽ ടൈപ്പ് ചെയ്യൂ.",
        _TA: "பத்து இலக்க மொபைல் நம்பரை உங்கள் போன் கீபேடில் டைப் செய்யுங்கள்.",
    },
    "go_ahead": {
        _EN: "Sure, go ahead.",
        _AR: "تفضل.",
        _ML: "ശരി, പറഞ്ഞോളൂ.",
        _TA: "சரி, சொல்லுங்கள்.",
    },

    # ------------------------------------------- said before the question
    "not_caught": {
        _EN: "Sorry, I didn't catch that.",
        _AR: "عذراً، ما فهمت عليك.",
        _ML: "ക്ഷമിക്കണം, എനിക്ക് മനസ്സിലായില്ല.",
        _TA: "மன்னிக்கவும், எனக்குப் புரியவில்லை.",
    },
    "date_not_caught": {
        _EN: "Sorry, I didn't get that date. I need the day, the month and the year.",
        _AR: "عذراً، ما فهمت التاريخ. أحتاج اليوم والشهر والسنة.",
        _ML: "ക്ഷമിക്കണം, തീയതി മനസ്സിലായില്ല. ദിവസവും മാസവും വർഷവും വേണം.",
        _TA: "மன்னிக்கவும், தேதி புரியவில்லை. நாள், மாதம், வருடம் வேண்டும்.",
    },
    "otp_length": {
        _EN: "Sorry, the code has {length} digits.",
        _AR: "عذراً، الرمز مكوّن من {length} أرقام.",
        _ML: "ക്ഷമിക്കണം, കോഡിന് {length} അക്കങ്ങളുണ്ട്.",
        _TA: "மன்னிக்கவும், குறியீட்டில் {length} இலக்கங்கள் உள்ளன.",
    },
    "yes_or_no": {
        _EN: "Sorry, I want to be sure. Please say yes or no.",
        _AR: "عذراً، أبغى أتأكد. قل نعم أو لا.",
        _ML: "ക്ഷമിക്കണം, എനിക്ക് ഉറപ്പാക്കണം. അതെ അല്ലെങ്കിൽ ഇല്ല എന്ന് പറയൂ.",
        _TA: "மன்னிக்கவும், நான் உறுதி செய்ய வேண்டும். ஆம் அல்லது இல்லை என்று சொல்லுங்கள்.",
    },
    "id_check_failed": {
        _EN: "Sorry, I may have misheard a digit.",
        _AR: "عذراً، يمكن سمعت رقم غلط.",
        _ML: "ക്ഷമിക്കണം, ഒരു അക്കം ഞാൻ തെറ്റായി കേട്ടിരിക്കാം.",
        _TA: "மன்னிக்கவும், ஒரு இலக்கத்தை நான் தவறாகக் கேட்டிருக்கலாம்.",
    },
    "id_length": {
        _EN: "Sorry, I heard {heard}. The number must be exactly 10 digits.",
        _AR: "عذراً، سمعت {heard}. الرقم لازم يكون عشرة أرقام بالضبط.",
        _ML: "ക്ഷമിക്കണം, ഞാൻ കേട്ടത് {heard}. നമ്പറിന് കൃത്യം പത്ത് അക്കങ്ങൾ വേണം.",
        _TA: "மன்னிக்கவும், நான் கேட்டது {heard}. நம்பர் சரியாகப் பத்து இலக்கங்கள் இருக்க வேண்டும்.",
    },
    "id_prefix": {
        _EN: "Sorry, I heard {heard}. The number must start with 1, 2, 3 or 4.",
        _AR: "عذراً، سمعت {heard}. الرقم لازم يبدأ بواحد أو اثنين أو ثلاثة أو أربعة.",
        _ML: "ക്ഷമിക്കണം, ഞാൻ കേട്ടത് {heard}. നമ്പർ ഒന്ന്, രണ്ട്, മൂന്ന്, അല്ലെങ്കിൽ നാലിൽ തുടങ്ങണം.",
        _TA: "மன்னிக்கவும், நான் கேட்டது {heard}. நம்பர் ஒன்று, இரண்டு, மூன்று அல்லது நான்கில் தொடங்க வேண்டும்.",
    },
    "id_typing_helps": {
        _EN: "I understand. Typing it helps us avoid a hearing mistake.",
        _AR: "فاهم عليك. الكتابة تساعدنا نتجنب أي خطأ في السمع.",
        _ML: "മനസ്സിലായി. ടൈപ്പ് ചെയ്താൽ കേൾവിയിലെ തെറ്റ് ഒഴിവാക്കാം.",
        _TA: "புரிகிறது. டைப் செய்தால் கேட்பதில் வரும் தவறைத் தவிர்க்கலாம்.",
    },
    "id_not_found": {
        _EN: "Sorry, I couldn't find that ID. Let's check it once more.",
        _AR: "عذراً، ما لقيت هذا الرقم. خلنا نتأكد منه مرة ثانية.",
        _ML: "ക്ഷമിക്കണം, ആ ഐഡി കണ്ടെത്താനായില്ല. ഒന്നുകൂടി നോക്കാം.",
        _TA: "மன்னிக்கவும், அந்த ஐடி கிடைக்கவில்லை. மறுபடியும் சரிபார்ப்போம்.",
    },
    "no_record": {
        _EN: "I couldn't find a matching record.",
        _AR: "ما لقيت سجل مطابق.",
        _ML: "യോജിക്കുന്ന രേഖ കണ്ടെത്താനായില്ല.",
        _TA: "பொருந்தும் பதிவு எதுவும் கிடைக்கவில்லை.",
    },
    "thanks": {
        _EN: "Thank you.",
        _AR: "شكراً لك.",
        _ML: "നന്ദി.",
        _TA: "நன்றி.",
    },
    "thanks_name": {
        _EN: "Thank you, {name}.",
        _AR: "شكراً لك يا {name}.",
        _ML: "നന്ദി, {name}.",
        _TA: "நன்றி, {name}.",
    },
    "name_noted": {
        _EN: "I have the name as {name}. Please tell me if that's wrong.",
        _AR: "الاسم {name}. إذا فيه خطأ قل لي.",
        _ML: "പേര് {name}. തെറ്റാണെങ്കിൽ പറയണേ.",
        _TA: "பெயர் {name}. தவறாக இருந்தால் சொல்லுங்கள்.",
    },
    "dob_noted": {
        _EN: "I have the date of birth as {dob}.",
        _AR: "تاريخ الميلاد {dob}.",
        _ML: "ജനനത്തീയതി {dob}.",
        _TA: "பிறந்த தேதி {dob}.",
    },
    "dob_mismatch": {
        _EN: "That date doesn't match our records. Let's try once more.",
        _AR: "التاريخ ما يطابق السجل عندنا. خلنا نجرب مرة ثانية.",
        _ML: "ആ തീയതി ഞങ്ങളുടെ രേഖയുമായി യോജിക്കുന്നില്ല. ഒന്നുകൂടി നോക്കാം.",
        _TA: "அந்தத் தேதி எங்கள் பதிவுடன் பொருந்தவில்லை. மறுபடியும் முயற்சி செய்வோம்.",
    },
    "mobile_invalid": {
        _EN: "Sorry, that number isn't right. A Saudi mobile is 10 digits and starts with 0 5.",
        _AR: "عذراً، الرقم مو مضبوط. رقم الجوال السعودي عشرة أرقام ويبدأ بـ 0 5.",
        _ML: "ക്ഷമിക്കണം, ആ നമ്പർ ശരിയല്ല. സൗദി മൊബൈൽ നമ്പറിന് പത്ത് അക്കമുണ്ട്, 0 5 ൽ തുടങ്ങും.",
        _TA: "மன்னிக்கவும், அந்த நம்பர் சரியில்லை. சவுதி மொபைல் நம்பர் பத்து இலக்கம், 0 5 இல் தொடங்கும்.",
    },
    "mobile_wrong": {
        _EN: "Sorry about that.",
        _AR: "عذراً على الخطأ.",
        _ML: "തെറ്റിയതിൽ ക്ഷമിക്കണം.",
        _TA: "தவறுக்கு மன்னிக்கவும்.",
    },
    "mobile_not_confirmed": {
        _EN: "Sorry, I'm not hearing the number clearly.",
        _AR: "عذراً، ما أسمع الرقم بوضوح.",
        _ML: "ക്ഷമിക്കണം, നമ്പർ വ്യക്തമായി കേൾക്കുന്നില്ല.",
        _TA: "மன்னிக்கவும், நம்பர் தெளிவாகக் கேட்கவில்லை.",
    },
    "otp_sent_new": {
        _EN: "Thank you. I've sent a verification code by SMS to that number.",
        _AR: "شكراً لك. أرسلت رمز تحقق برسالة نصية على هذا الرقم.",
        _ML: "നന്ദി. ആ നമ്പറിലേക്ക് എസ് എം എസ് വഴി ഒരു വെരിഫിക്കേഷൻ കോഡ് അയച്ചിട്ടുണ്ട്.",
        _TA: "நன்றி. அந்த நம்பருக்கு எஸ் எம் எஸ் மூலம் ஒரு சரிபார்ப்புக் குறியீடு அனுப்பியிருக்கிறேன்.",
    },
    "otp_sent_file": {
        _EN: "To confirm your identity, I've sent a verification code by SMS to the mobile number on the file.",
        _AR: "للتأكد من هويتك، أرسلت رمز تحقق برسالة نصية على رقم الجوال المسجل في الملف.",
        _ML: "നിങ്ങളാരാണെന്ന് ഉറപ്പാക്കാൻ, ഫയലിലുള്ള മൊബൈൽ നമ്പറിലേക്ക് എസ് എം എസ് വഴി ഒരു വെരിഫിക്കേഷൻ കോഡ് "
             "അയച്ചിട്ടുണ്ട്.",
        _TA: "உங்கள் அடையாளத்தை உறுதி செய்ய, ஃபைலில் உள்ள மொபைல் நம்பருக்கு எஸ் எம் எஸ் மூலம் ஒரு "
             "சரிபார்ப்புக் குறியீடு அனுப்பியிருக்கிறேன்.",
    },
    "otp_wrong": {
        _EN: "That code is not correct. Please check the SMS.",
        _AR: "الرمز غير صحيح. تأكد من الرسالة النصية.",
        _ML: "ആ കോഡ് ശരിയല്ല. എസ് എം എസ് നോക്കൂ.",
        _TA: "அந்தக் குறியீடு சரியில்லை. எஸ் எம் எஸ் பாருங்கள்.",
    },
    "appointment_found": {
        _EN: "Your appointment is with {who}, on {when}.",
        _AR: "موعدك مع {who}، يوم {when}.",
        _ML: "നിങ്ങളുടെ അപ്പോയിന്റ്മെന്റ്: {who}, {when}.",
        _TA: "உங்கள் அப்பாயிண்ட்மெண்ட்: {who}, {when}.",
    },
    "slot_taken": {
        _EN: "Sorry, that time was just taken.",
        _AR: "عذراً، هذا الوقت انحجز قبل شوي.",
        _ML: "ക്ഷമിക്കണം, ആ സമയം ഇപ്പോൾ മറ്റൊരാൾ എടുത്തു.",
        _TA: "மன்னிக்கவும், அந்த நேரத்தை இப்போதுதான் வேறு ஒருவர் எடுத்துவிட்டார்.",
    },
    "hold_expired": {
        _EN: "Sorry, that time is no longer held.",
        _AR: "عذراً، انتهت مدة حجز هذا الوقت.",
        _ML: "ക്ഷമിക്കണം, ആ സമയം മാറ്റിവെച്ചതിന്റെ കാലാവധി കഴിഞ്ഞു.",
        _TA: "மன்னிக்கவும், அந்த நேரத்தை ஒதுக்கி வைத்த காலம் முடிந்துவிட்டது.",
    },
    "hold_expired_unchanged": {
        _EN: "Sorry, that time is no longer held. Your current appointment has not changed.",
        _AR: "عذراً، انتهت مدة حجز هذا الوقت. موعدك الحالي ما تغيّر.",
        _ML: "ക്ഷമിക്കണം, ആ സമയം മാറ്റിവെച്ചതിന്റെ കാലാവധി കഴിഞ്ഞു. നിലവിലെ അപ്പോയിന്റ്മെന്റിന് മാറ്റമില്ല.",
        _TA: "மன்னிக்கவும், அந்த நேரத்தை ஒதுக்கி வைத்த காலம் முடிந்துவிட்டது. தற்போதைய அப்பாயிண்ட்மெண்ட் "
             "மாறவில்லை.",
    },
    "no_problem": {
        _EN: "No problem.",
        _AR: "ولا يهمك.",
        _ML: "സാരമില്ല.",
        _TA: "பரவாயில்லை.",
    },
    "no_problem_unchanged": {
        _EN: "No problem. Your current appointment has not changed.",
        _AR: "ولا يهمك. موعدك الحالي ما تغيّر.",
        _ML: "സാരമില്ല. നിലവിലെ അപ്പോയിന്റ്മെന്റിന് മാറ്റമില്ല.",
        _TA: "பரவாயில்லை. தற்போதைய அப்பாயிண்ட்மெண்ட் மாறவில்லை.",
    },
    "no_other_slots": {
        _EN: "Sorry, I have no other times that fit.",
        _AR: "عذراً، ما عندي أوقات ثانية مناسبة.",
        _ML: "ക്ഷമിക്കണം, യോജിക്കുന്ന മറ്റ് സമയങ്ങളില്ല.",
        _TA: "மன்னிக்கவும், பொருத்தமான வேறு நேரங்கள் இல்லை.",
    },
    "same_doctor_only": {
        _EN: "Sorry, an appointment can only be moved with the same doctor.",
        _AR: "عذراً، نقل الموعد يكون مع نفس الدكتور فقط.",
        _ML: "ക്ഷമിക്കണം, അതേ ഡോക്ടറുടെ മറ്റൊരു സമയത്തേക്ക് മാത്രമേ മാറ്റാൻ കഴിയൂ.",
        _TA: "மன்னிக்கவும், அதே டாக்டரிடம் வேறு நேரத்துக்கு மட்டுமே மாற்ற முடியும்.",
    },
    "booked": {
        _EN: "Your appointment is booked.",
        _AR: "تم حجز موعدك.",
        _ML: "നിങ്ങളുടെ അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു.",
        _TA: "உங்கள் அப்பாயிண்ட்மெண்ட் புக் ஆகிவிட்டது.",
    },
    "moved": {
        _EN: "Your appointment has been moved.",
        _AR: "تم تغيير موعدك.",
        _ML: "നിങ്ങളുടെ അപ്പോയിന്റ്മെന്റിന്റെ സമയം മാറ്റി.",
        _TA: "உங்கள் அப்பாயிண்ட்மெண்ட் நேரம் மாற்றப்பட்டது.",
    },
    "cancelled": {
        _EN: "Your appointment is cancelled.",
        _AR: "تم إلغاء موعدك.",
        _ML: "നിങ്ങളുടെ അപ്പോയിന്റ്മെന്റ് റദ്ദാക്കി.",
        _TA: "உங்கள் அப்பாயிண்ட்மெண்ட் ரத்து செய்யப்பட்டது.",
    },
    "kept": {
        _EN: "Okay, your appointment stays as it is.",
        _AR: "تمام، موعدك باقي مثل ما هو.",
        _ML: "ശരി, നിങ്ങളുടെ അപ്പോയിന്റ്മെന്റ് അതുപോലെ തന്നെ തുടരും.",
        _TA: "சரி, உங்கள் அப்பாயிண்ட்மெண்ட் அப்படியே இருக்கும்.",
    },
    "sent_whatsapp": {
        _EN: "I've sent you the details by WhatsApp.",
        _AR: "أرسلت لك التفاصيل على الواتساب.",
        _ML: "വിവരങ്ങൾ വാട്സാപ്പിൽ അയച്ചിട്ടുണ്ട്.",
        _TA: "விவரங்களை வாட்ஸ்அப்பில் அனுப்பியிருக்கிறேன்.",
    },
    "sent_sms": {
        _EN: "I've sent you the details by SMS.",
        _AR: "أرسلت لك التفاصيل برسالة نصية.",
        _ML: "വിവരങ്ങൾ എസ് എം എസ് ആയി അയച്ചിട്ടുണ്ട്.",
        _TA: "விவரங்களை எஸ் எம் எஸ் மூலம் அனுப்பியிருக்கிறேன்.",
    },
    "of_course": {
        _EN: "Of course.",
        _AR: "أكيد.",
        _ML: "തീർച്ചയായും.",
        _TA: "கண்டிப்பாக.",
    },

    # -------------------------------------------------------------- payment
    "pay_insurance": {
        _EN: "Payment is through your insurance.",
        _AR: "والدفع عن طريق التأمين.",
        _ML: "പണമടയ്ക്കുന്നത് നിങ്ങളുടെ ഇൻഷുറൻസ് വഴിയാണ്.",
        _TA: "கட்டணம் உங்கள் இன்சூரன்ஸ் மூலம்.",
    },
    "pay_self": {
        _EN: "You'll pay for the visit yourself, at the hospital.",
        _AR: "والدفع عليك في المستشفى، بدون تأمين.",
        _ML: "ഈ സന്ദർശനത്തിന്റെ പണം നിങ്ങൾ തന്നെ ആശുപത്രിയിൽ അടയ്ക്കണം.",
        _TA: "இந்த வருகைக்கான கட்டணத்தை நீங்களே மருத்துவமனையில் செலுத்த வேண்டும்.",
    },
    "pay_self_not_covered": {
        _EN: "Your insurance does not cover this clinic for this visit, so you'll pay for it yourself.",
        _AR: "التأمين ما يغطي هذي العيادة لهذي الزيارة، فالدفع بيكون عليك.",
        _ML: "ഈ സന്ദർശനത്തിന് ഈ ക്ലിനിക്ക് നിങ്ങളുടെ ഇൻഷുറൻസിൽ ഉൾപ്പെടുന്നില്ല, അതിനാൽ പണം നിങ്ങൾ തന്നെ അടയ്ക്കണം.",
        _TA: "இந்த வருகைக்கு இந்த கிளினிக் உங்கள் இன்சூரன்ஸில் சேராது, அதனால் கட்டணத்தை நீங்களே செலுத்த வேண்டும்.",
    },

    # ----------------------------------------- reasons before a transfer
    "why_not_understood": {
        _EN: "Sorry, I'm having trouble understanding.",
        _AR: "عذراً، أواجه صعوبة في الفهم.",
        _ML: "ക്ഷമിക്കണം, എനിക്ക് മനസ്സിലാക്കാൻ ബുദ്ധിമുട്ടുണ്ട്.",
        _TA: "மன்னிக்கவும், எனக்குப் புரிந்துகொள்ளச் சிரமமாக இருக்கிறது.",
    },
    "why_system_down": {
        _EN: "Sorry, our system is not responding right now.",
        _AR: "عذراً، النظام ما يستجيب حالياً.",
        _ML: "ക്ഷമിക്കണം, ഞങ്ങളുടെ സിസ്റ്റം ഇപ്പോൾ പ്രതികരിക്കുന്നില്ല.",
        _TA: "மன்னிக்கவும், எங்கள் சிஸ்டம் இப்போது பதிலளிக்கவில்லை.",
    },
    "why_error": {
        _EN: "Sorry, something went wrong on our side.",
        _AR: "عذراً، صار خطأ من جهتنا.",
        _ML: "ക്ഷമിക്കണം, ഞങ്ങളുടെ ഭാഗത്ത് ഒരു തകരാർ സംഭവിച്ചു.",
        _TA: "மன்னிக்கவும், எங்கள் பக்கத்தில் ஒரு கோளாறு ஏற்பட்டது.",
    },
    "why_id": {
        _EN: "Sorry, I couldn't check the ID number.",
        _AR: "عذراً، ما قدرت أتحقق من رقم الهوية.",
        _ML: "ക്ഷമിക്കണം, ഐഡി നമ്പർ പരിശോധിക്കാൻ കഴിഞ്ഞില്ല.",
        _TA: "மன்னிக்கவும், ஐடி நம்பரைச் சரிபார்க்க முடியவில்லை.",
    },
    "why_mobile": {
        _EN: "Sorry, I couldn't take the mobile number.",
        _AR: "عذراً، ما قدرت آخذ رقم الجوال.",
        _ML: "ക്ഷമിക്കണം, മൊബൈൽ നമ്പർ എടുക്കാൻ കഴിഞ്ഞില്ല.",
        _TA: "மன்னிக்கவும், மொபைல் நம்பரை எடுக்க முடியவில்லை.",
    },
    "why_identity": {
        _EN: "Sorry, I couldn't confirm your identity by phone.",
        _AR: "عذراً، ما قدرت أتأكد من هويتك بالهاتف.",
        _ML: "ക്ഷമിക്കണം, നിങ്ങളാരാണെന്ന് ഫോണിലൂടെ ഉറപ്പാക്കാൻ കഴിഞ്ഞില്ല.",
        _TA: "மன்னிக்கவும், போன் மூலம் உங்கள் அடையாளத்தை உறுதி செய்ய முடியவில்லை.",
    },
    "why_otp": {
        _EN: "Sorry, I couldn't verify the code.",
        _AR: "عذراً، ما قدرت أتحقق من الرمز.",
        _ML: "ക്ഷമിക്കണം, കോഡ് പരിശോധിക്കാൻ കഴിഞ്ഞില്ല.",
        _TA: "மன்னிக்கவும், குறியீட்டைச் சரிபார்க்க முடியவில்லை.",
    },
    "why_registration": {
        _EN: "Sorry, I couldn't complete the registration.",
        _AR: "عذراً، ما قدرت أكمل التسجيل.",
        _ML: "ക്ഷമിക്കണം, രജിസ്ട്രേഷൻ പൂർത്തിയാക്കാൻ കഴിഞ്ഞില്ല.",
        _TA: "மன்னிக்கவும், பதிவை முடிக்க முடியவில்லை.",
    },
    "why_consent": {
        _EN: "I understand. I can't open a file without your consent.",
        _AR: "مفهوم. ما أقدر أفتح ملف بدون موافقتك.",
        _ML: "മനസ്സിലായി. നിങ്ങളുടെ സമ്മതമില്ലാതെ ഫയൽ തുറക്കാൻ കഴിയില്ല.",
        _TA: "புரிகிறது. உங்கள் சம்மதம் இல்லாமல் ஃபைல் திறக்க முடியாது.",
    },
    "why_no_slots": {
        _EN: "Sorry, there are no open times in the next two weeks.",
        _AR: "عذراً، ما فيه مواعيد متاحة خلال الأسبوعين الجايين.",
        _ML: "ക്ഷമിക്കണം, അടുത്ത രണ്ടാഴ്ചയിൽ ഒഴിവുള്ള സമയമില്ല.",
        _TA: "மன்னிக்கவும், அடுத்த இரண்டு வாரங்களில் காலியான நேரம் இல்லை.",
    },
    "why_cutoff": {
        _EN: "I'm sorry. By hospital policy, appointments can't be changed or cancelled by phone within "
             "24 hours of the visit.",
        _AR: "عذراً. حسب سياسة المستشفى، ما نقدر نغيّر أو نلغي الموعد بالهاتف إذا باقي عليه أقل من "
             "24 ساعة.",
        _ML: "ക്ഷമിക്കണം. ആശുപത്രിയുടെ നയപ്രകാരം, സന്ദർശനത്തിന് 24 മണിക്കൂറിനുള്ളിൽ ഫോണിലൂടെ അപ്പോയിന്റ്മെന്റ് "
             "മാറ്റാനോ റദ്ദാക്കാനോ കഴിയില്ല.",
        _TA: "மன்னிக்கவும். மருத்துவமனை விதிப்படி, வருகைக்கு 24 மணி நேரத்துக்குள் போன் மூலம் "
             "அப்பாயிண்ட்மெண்ட்டை மாற்றவோ ரத்து செய்யவோ முடியாது.",
    },
    "why_cancel_failed": {
        _EN: "Sorry, I couldn't complete the cancellation.",
        _AR: "عذراً، ما قدرت أكمل الإلغاء.",
        _ML: "ക്ഷമിക്കണം, റദ്ദാക്കൽ പൂർത്തിയാക്കാൻ കഴിഞ്ഞില്ല.",
        _TA: "மன்னிக்கவும், ரத்து செய்வதை முடிக்க முடியவில்லை.",
    },

    # ------------------------------------------------------ end of the call
    "transfer": {
        _EN: "I'm transferring you to our reception team now. They will have the details of this call.",
        _AR: "بحوّلك الحين على موظفي الاستقبال، وبتكون عندهم تفاصيل المكالمة.",
        _ML: "ഞാൻ നിങ്ങളെ ഇപ്പോൾ റിസപ്ഷനിലേക്ക് മാറ്റുകയാണ്. ഈ കോളിന്റെ വിവരങ്ങൾ അവർക്ക് ലഭിക്കും.",
        _TA: "இப்போது உங்களை ரிசப்ஷனுக்கு மாற்றுகிறேன். இந்த அழைப்பின் விவரங்கள் அவர்களிடம் இருக்கும்.",
    },
    "emergency": {
        _EN: "This may be a medical emergency. Please hang up and call 9 9 7 now, or go to the nearest "
             "emergency department.",
        _AR: "هذي ممكن تكون حالة طارئة. لو سمحت أغلق الخط واتصل على 9 9 7 الحين، أو توجّه لأقرب طوارئ.",
        _ML: "ഇത് ഒരു മെഡിക്കൽ എമർജൻസി ആകാം. ഫോൺ കട്ട് ചെയ്ത് ഇപ്പോൾ തന്നെ 9 9 7 ൽ വിളിക്കൂ, അല്ലെങ്കിൽ "
             "ഏറ്റവും അടുത്തുള്ള എമർജൻസി വിഭാഗത്തിലേക്ക് പോകൂ.",
        _TA: "இது ஒரு மருத்துவ அவசரநிலையாக இருக்கலாம். இந்த அழைப்பைத் துண்டித்து உடனே 9 9 7 ஐ அழையுங்கள், "
             "அல்லது அருகிலுள்ள அவசர சிகிச்சைப் பிரிவுக்குச் செல்லுங்கள்.",
    },
    "goodbye": {
        _EN: "Thank you for calling. Take care. Goodbye!",
        _AR: "شكراً لاتصالك. في أمان الله.",
        _ML: "വിളിച്ചതിന് നന്ദി. നമസ്കാരം!",
        _TA: "அழைத்ததற்கு நன்றி. வணக்கம்!",
    },
    "goodbye_name": {
        _EN: "Thank you for calling, {name}. Take care. Goodbye!",
        _AR: "شكراً لاتصالك يا {name}. في أمان الله.",
        _ML: "വിളിച്ചതിന് നന്ദി, {name}. നമസ്കാരം!",
        _TA: "அழைத்ததற்கு நன்றி, {name}. வணக்கம்!",
    },
}


def phrase(key: str, language: Optional[Language], **values: Any) -> str:
    """One line in the caller's language (English until a language is chosen)."""
    return PHRASES[key][language or Language.ENGLISH].format(**values)


def split_arabic_english(text: str) -> list[tuple[Language, str]]:
    """The Arabic and English parts of a line, in order. Numbers and signs stay with the words before them."""
    parts: list[tuple[Language, list[str]]] = []
    for word in text.split():
        if any("\u0600" <= c <= "\u06ff" for c in word if c.isalpha()):
            language = _AR
        elif any(c.isalpha() for c in word) or not parts:
            language = _EN
        else:
            language = parts[-1][0]
        if not parts or parts[-1][0] != language:
            parts.append((language, []))
        parts[-1][1].append(word)
    return [(language, " ".join(words)) for language, words in parts]
