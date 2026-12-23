"""
phrases.py
----------
The exact words the agent speaks at every fixed step, in English and Arabic.

The FSM picks the line (`HospitalFSM._speech`) and agent.py speaks it as it is,
without asking the LLM to word it. That saves one LLM call on most turns and
keeps the wording the same on every call. Steps that need judgement (choosing a
clinic, explaining that a doctor was not found) have no line here: there the
LLM still words the reply from the CURRENT STEP block.

Keep the first sentence of a line short: speech starts once the first sentence
is ready. Both languages must say the same thing.
"""

from __future__ import annotations

from typing import Any, Optional

from config import Language

_EN, _AR = Language.ENGLISH, Language.ARABIC

PHRASES: dict[str, dict[Language, str]] = {
    # ------------------------------------------------------------- questions
    "ask_intent": {
        _EN: "Would you like to book, reschedule or cancel an appointment?",
        _AR: "تبغى تحجز موعد، أو تغيّر موعد، أو تلغي موعد؟",
    },
    "ask_for_whom": {
        _EN: "Of course, I can help you with that. Is the appointment for you, or for someone else, "
             "like a family member?",
        _AR: "أكيد، أقدر أساعدك. الموعد لك، أو لشخص ثاني، مثل أحد من العائلة؟",
    },
    "ask_for_whom_again": {
        _EN: "Is the appointment for you, or for someone else?",
        _AR: "الموعد لك، أو لشخص ثاني؟",
    },
    "ask_visited": {
        _EN: "Have you visited us before?",
        _AR: "هل سبق وزرتنا من قبل؟",
    },
    "ask_visited_patient": {
        _EN: "Has the patient visited us before?",
        _AR: "هل سبق للمريض زيارتنا من قبل؟",
    },
    "ask_id": {
        _EN: "Please tell me your 10-digit National ID, Iqama or Border number. You can also type it on "
             "the keypad.",
        _AR: "عطني رقم الهوية أو الإقامة أو رقم الحدود، عشرة أرقام. وتقدر تكتبه على لوحة المفاتيح.",
    },
    "ask_id_patient": {
        _EN: "Please tell me the patient's 10-digit National ID, Iqama or Border number. You can also type "
             "it on the keypad.",
        _AR: "عطني رقم هوية المريض أو إقامته أو رقم الحدود، عشرة أرقام. وتقدر تكتبه على لوحة المفاتيح.",
    },
    "ask_dob": {
        _EN: "Could you tell me your date of birth, please?",
        _AR: "ممكن تعطيني تاريخ ميلادك؟",
    },
    "ask_dob_patient": {
        _EN: "Could you tell me the patient's date of birth, please?",
        _AR: "ممكن تعطيني تاريخ ميلاد المريض؟",
    },
    "ask_consent": {
        _EN: "Welcome, we're glad you chose us. I'll open a new file for you, which only takes a minute. "
             "Do I have your verbal consent, under the Saudi Personal Data Protection Law, to create a "
             "medical file using your name, date of birth, ID number and mobile number?",
        _AR: "أهلاً وسهلاً، سعداء باختيارك لنا. بفتح لك ملف جديد، وما ياخذ إلا دقيقة. هل توافق، حسب نظام "
             "حماية البيانات الشخصية السعودي، على إنشاء ملف طبي باستخدام اسمك وتاريخ ميلادك ورقم هويتك "
             "ورقم جوالك؟",
    },
    "ask_consent_patient": {
        _EN: "Welcome, we're glad you chose us. I'll open a new file for the patient, which only takes a "
             "minute. Do I have your verbal consent, under the Saudi Personal Data Protection Law, to "
             "create a medical file using the patient's name, date of birth, ID number and mobile number?",
        _AR: "أهلاً وسهلاً، سعداء باختيارك لنا. بفتح ملف جديد للمريض، وما ياخذ إلا دقيقة. هل توافق، حسب "
             "نظام حماية البيانات الشخصية السعودي، على إنشاء ملف طبي باستخدام اسم المريض وتاريخ ميلاده "
             "ورقم هويته ورقم الجوال؟",
    },
    "ask_consent_again": {
        _EN: "Do I have your consent to create the medical file? Please say yes or no.",
        _AR: "هل توافق على إنشاء الملف الطبي؟ قل نعم أو لا.",
    },
    "ask_name": {
        _EN: "What is your full name, please?",
        _AR: "ممكن تعطيني اسمك الكامل؟",
    },
    "ask_name_patient": {
        _EN: "What is the patient's full name, please?",
        _AR: "ممكن تعطيني اسم المريض الكامل؟",
    },
    "ask_mobile": {
        _EN: "Which Saudi mobile number can we use for SMS messages?",
        _AR: "وش رقم الجوال السعودي اللي نرسل عليه الرسائل النصية؟",
    },
    "ask_mobile_correct": {
        _EN: "I have the mobile number as {mobile}. Is that correct?",
        _AR: "رقم الجوال {mobile}. صحيح؟",
    },
    "ask_otp": {
        _EN: "Please read out the {length}-digit code, or type it on the keypad.",
        _AR: "اقرأ لي الرمز المكوّن من {length} أرقام، أو اكتبه على لوحة المفاتيح.",
    },
    "ask_severe": {
        _EN: "Do you have any trouble breathing, chest pain, or anything that feels severe right now?",
        _AR: "هل عندك صعوبة في التنفس، أو ألم في الصدر، أو أي شي تحس إنه شديد الحين؟",
    },
    "ask_severe_patient": {
        _EN: "Does the patient have any trouble breathing, chest pain, or anything that feels severe right now?",
        _AR: "هل عند المريض صعوبة في التنفس، أو ألم في الصدر، أو أي شي شديد الحين؟",
    },
    "ask_which_slot": {
        _EN: "I have {options}. Which one do you prefer?",
        _AR: "عندي {options}. أي موعد يناسبك؟",
    },
    "ask_one_slot": {
        _EN: "I have {options}. Does that suit you?",
        _AR: "عندي {options}. يناسبك؟",
    },
    "ask_book": {
        _EN: "Let me confirm. The appointment is for {patient}, with {doctor} in the {clinic}, on {when}. "
             "{payment} Shall I book it?",
        _AR: "خلني أتأكد معك. الموعد باسم {patient}، مع {doctor} في {clinic}، يوم {when}. {payment} أأكد الحجز؟",
    },
    "ask_move": {
        _EN: "Let me confirm. I'll move the appointment from {old} to {new}, with {doctor}. {payment} "
             "Shall I move it?",
        _AR: "خلني أتأكد معك. بنقل الموعد من يوم {old} إلى يوم {new}، مع {doctor}. {payment} أأكد التغيير؟",
    },
    "ask_cancel": {
        _EN: "Let me confirm. You'd like to cancel the appointment with {who}, on {when}. Shall I cancel it?",
        _AR: "خلني أتأكد معك. تبغى تلغي الموعد مع {who}، يوم {when}. ألغيه؟",
    },
    "ask_which_appointment": {
        _EN: "I can see these appointments: {appointments}. Which one do you mean?",
        _AR: "عندك هذي المواعيد: {appointments}. أي موعد تقصد؟",
    },
    "ask_new_time": {
        _EN: "Which day or time of day would you like instead?",
        _AR: "أي يوم أو أي وقت يناسبك بداله؟",
    },
    "ask_move_instead": {
        _EN: "Before I cancel it, would you like to move it to another time instead?",
        _AR: "قبل ما ألغيه، تبغى أنقله لوقت ثاني بدل الإلغاء؟",
    },
    "ask_whatsapp": {
        _EN: "May I send the confirmation and a reminder to your WhatsApp?",
        _AR: "تسمح لي أرسل لك التأكيد وتذكير بالموعد على الواتساب؟",
    },
    "ask_whatsapp_patient": {
        _EN: "May I send the confirmation and a reminder by WhatsApp to the mobile number on the patient's file?",
        _AR: "تسمح لي أرسل التأكيد وتذكير بالموعد بالواتساب على رقم الجوال المسجل في ملف المريض؟",
    },
    "ask_anything_else": {
        _EN: "Is there anything else I can help you with today?",
        _AR: "فيه شي ثاني أقدر أساعدك فيه اليوم؟",
    },

    # ---------------------------------------------------------- asked again
    "type_id": {
        _EN: "Please type the 10-digit ID number on your phone keypad.",
        _AR: "لو سمحت اكتب رقم الهوية، عشرة أرقام، على لوحة مفاتيح الجوال.",
    },
    "repeat_id": {
        _EN: "Please say it again slowly, or type it on the keypad.",
        _AR: "لو سمحت قله مرة ثانية ببطء، أو اكتبه على لوحة المفاتيح.",
    },
    "repeat_id_last": {
        _EN: "Please say it slowly, three digits at a time, or type it on the keypad.",
        _AR: "لو سمحت قله ببطء، ثلاثة أرقام كل مرة، أو اكتبه على لوحة المفاتيح.",
    },
    "repeat_mobile": {
        _EN: "Please say the mobile number again.",
        _AR: "لو سمحت قل رقم الجوال مرة ثانية.",
    },
    "type_mobile": {
        _EN: "Please type the 10-digit mobile number on your phone keypad.",
        _AR: "لو سمحت اكتب رقم الجوال، عشرة أرقام، على لوحة المفاتيح.",
    },
    "go_ahead": {
        _EN: "Sure, go ahead.",
        _AR: "تفضل.",
    },

    # ------------------------------------------- said before the question
    "not_caught": {
        _EN: "Sorry, I didn't catch that.",
        _AR: "عذراً، ما فهمت عليك.",
    },
    "date_not_caught": {
        _EN: "Sorry, I didn't get that date. I need the day, the month and the year.",
        _AR: "عذراً، ما فهمت التاريخ. أحتاج اليوم والشهر والسنة.",
    },
    "otp_length": {
        _EN: "Sorry, the code has {length} digits.",
        _AR: "عذراً، الرمز مكوّن من {length} أرقام.",
    },
    "yes_or_no": {
        _EN: "Sorry, I want to be sure. Please say yes or no.",
        _AR: "عذراً، أبغى أتأكد. قل نعم أو لا.",
    },
    "id_check_failed": {
        _EN: "Sorry, I may have misheard a digit.",
        _AR: "عذراً، يمكن سمعت رقم غلط.",
    },
    "id_length": {
        _EN: "Sorry, I heard {heard}. The number must be exactly 10 digits.",
        _AR: "عذراً، سمعت {heard}. الرقم لازم يكون عشرة أرقام بالضبط.",
    },
    "id_prefix": {
        _EN: "Sorry, I heard {heard}. The number must start with 1, 2, 3 or 4.",
        _AR: "عذراً، سمعت {heard}. الرقم لازم يبدأ بواحد أو اثنين أو ثلاثة أو أربعة.",
    },
    "id_typing_helps": {
        _EN: "I understand. Typing it helps us avoid a hearing mistake.",
        _AR: "فاهم عليك. الكتابة تساعدنا نتجنب أي خطأ في السمع.",
    },
    "id_not_found": {
        _EN: "Sorry, I couldn't find that ID. Let's check it once more.",
        _AR: "عذراً، ما لقيت هذا الرقم. خلنا نتأكد منه مرة ثانية.",
    },
    "no_record": {
        _EN: "I couldn't find a matching record.",
        _AR: "ما لقيت سجل مطابق.",
    },
    "thanks": {
        _EN: "Thank you.",
        _AR: "شكراً لك.",
    },
    "thanks_name": {
        _EN: "Thank you, {name}.",
        _AR: "شكراً لك يا {name}.",
    },
    "name_noted": {
        _EN: "I have the name as {name}. Please tell me if that's wrong.",
        _AR: "الاسم {name}. إذا فيه خطأ قل لي.",
    },
    "dob_noted": {
        _EN: "I have the date of birth as {dob}.",
        _AR: "تاريخ الميلاد {dob}.",
    },
    "dob_mismatch": {
        _EN: "That date doesn't match our records. Let's try once more.",
        _AR: "التاريخ ما يطابق السجل عندنا. خلنا نجرب مرة ثانية.",
    },
    "mobile_invalid": {
        _EN: "Sorry, that number isn't right. A Saudi mobile is 10 digits and starts with 0 5.",
        _AR: "عذراً، الرقم مو مضبوط. رقم الجوال السعودي عشرة أرقام ويبدأ بـ 0 5.",
    },
    "mobile_wrong": {
        _EN: "Sorry about that.",
        _AR: "عذراً على الخطأ.",
    },
    "mobile_not_confirmed": {
        _EN: "Sorry, I'm not hearing the number clearly.",
        _AR: "عذراً، ما أسمع الرقم بوضوح.",
    },
    "otp_sent_new": {
        _EN: "Thank you. I've sent a verification code by SMS to that number.",
        _AR: "شكراً لك. أرسلت رمز تحقق برسالة نصية على هذا الرقم.",
    },
    "otp_sent_file": {
        _EN: "To confirm your identity, I've sent a verification code by SMS to the mobile number on the file.",
        _AR: "للتأكد من هويتك، أرسلت رمز تحقق برسالة نصية على رقم الجوال المسجل في الملف.",
    },
    "otp_wrong": {
        _EN: "That code is not correct. Please check the SMS.",
        _AR: "الرمز غير صحيح. تأكد من الرسالة النصية.",
    },
    "appointment_found": {
        _EN: "Your appointment is with {who}, on {when}.",
        _AR: "موعدك مع {who}، يوم {when}.",
    },
    "slot_taken": {
        _EN: "Sorry, that time was just taken.",
        _AR: "عذراً، هذا الوقت انحجز قبل شوي.",
    },
    "hold_expired": {
        _EN: "Sorry, that time is no longer held.",
        _AR: "عذراً، انتهت مدة حجز هذا الوقت.",
    },
    "hold_expired_unchanged": {
        _EN: "Sorry, that time is no longer held. Your current appointment has not changed.",
        _AR: "عذراً، انتهت مدة حجز هذا الوقت. موعدك الحالي ما تغيّر.",
    },
    "no_problem": {
        _EN: "No problem.",
        _AR: "ولا يهمك.",
    },
    "no_problem_unchanged": {
        _EN: "No problem. Your current appointment has not changed.",
        _AR: "ولا يهمك. موعدك الحالي ما تغيّر.",
    },
    "no_other_slots": {
        _EN: "Sorry, I have no other times that fit.",
        _AR: "عذراً، ما عندي أوقات ثانية مناسبة.",
    },
    "same_doctor_only": {
        _EN: "Sorry, an appointment can only be moved with the same doctor.",
        _AR: "عذراً، نقل الموعد يكون مع نفس الدكتور فقط.",
    },
    "booked": {
        _EN: "Your appointment is booked.",
        _AR: "تم حجز موعدك.",
    },
    "moved": {
        _EN: "Your appointment has been moved.",
        _AR: "تم تغيير موعدك.",
    },
    "cancelled": {
        _EN: "Your appointment is cancelled.",
        _AR: "تم إلغاء موعدك.",
    },
    "kept": {
        _EN: "Okay, your appointment stays as it is.",
        _AR: "تمام، موعدك باقي مثل ما هو.",
    },
    "sent_whatsapp": {
        _EN: "I've sent you the details by WhatsApp.",
        _AR: "أرسلت لك التفاصيل على الواتساب.",
    },
    "sent_sms": {
        _EN: "I've sent you the details by SMS.",
        _AR: "أرسلت لك التفاصيل برسالة نصية.",
    },
    "of_course": {
        _EN: "Of course.",
        _AR: "أكيد.",
    },

    # -------------------------------------------------------------- payment
    "pay_insurance": {
        _EN: "Payment is through your insurance.",
        _AR: "والدفع عن طريق التأمين.",
    },
    "pay_self": {
        _EN: "You'll pay for the visit yourself, at the hospital.",
        _AR: "والدفع عليك في المستشفى، بدون تأمين.",
    },
    "pay_self_not_covered": {
        _EN: "Your insurance does not cover this clinic for this visit, so you'll pay for it yourself.",
        _AR: "التأمين ما يغطي هذي العيادة لهذي الزيارة، فالدفع بيكون عليك.",
    },

    # ----------------------------------------- reasons before a transfer
    "why_not_understood": {
        _EN: "Sorry, I'm having trouble understanding.",
        _AR: "عذراً، أواجه صعوبة في الفهم.",
    },
    "why_system_down": {
        _EN: "Sorry, our system is not responding right now.",
        _AR: "عذراً، النظام ما يستجيب حالياً.",
    },
    "why_error": {
        _EN: "Sorry, something went wrong on our side.",
        _AR: "عذراً، صار خطأ من جهتنا.",
    },
    "why_id": {
        _EN: "Sorry, I couldn't check the ID number.",
        _AR: "عذراً، ما قدرت أتحقق من رقم الهوية.",
    },
    "why_mobile": {
        _EN: "Sorry, I couldn't take the mobile number.",
        _AR: "عذراً، ما قدرت آخذ رقم الجوال.",
    },
    "why_identity": {
        _EN: "Sorry, I couldn't confirm your identity by phone.",
        _AR: "عذراً، ما قدرت أتأكد من هويتك بالهاتف.",
    },
    "why_otp": {
        _EN: "Sorry, I couldn't verify the code.",
        _AR: "عذراً، ما قدرت أتحقق من الرمز.",
    },
    "why_registration": {
        _EN: "Sorry, I couldn't complete the registration.",
        _AR: "عذراً، ما قدرت أكمل التسجيل.",
    },
    "why_consent": {
        _EN: "I understand. I can't open a file without your consent.",
        _AR: "مفهوم. ما أقدر أفتح ملف بدون موافقتك.",
    },
    "why_no_slots": {
        _EN: "Sorry, there are no open times in the next two weeks.",
        _AR: "عذراً، ما فيه مواعيد متاحة خلال الأسبوعين الجايين.",
    },
    "why_cutoff": {
        _EN: "I'm sorry. By hospital policy, appointments can't be changed or cancelled by phone within "
             "24 hours of the visit.",
        _AR: "عذراً. حسب سياسة المستشفى، ما نقدر نغيّر أو نلغي الموعد بالهاتف إذا باقي عليه أقل من "
             "24 ساعة.",
    },
    "why_cancel_failed": {
        _EN: "Sorry, I couldn't complete the cancellation.",
        _AR: "عذراً، ما قدرت أكمل الإلغاء.",
    },

    # ------------------------------------------------------ end of the call
    "transfer": {
        _EN: "I'm transferring you to our reception team now. They will have the details of this call.",
        _AR: "بحوّلك الحين على موظفي الاستقبال، وبتكون عندهم تفاصيل المكالمة.",
    },
    "emergency": {
        _EN: "This may be a medical emergency. Please hang up and call 9 9 7 now, or go to the nearest "
             "emergency department.",
        _AR: "هذي ممكن تكون حالة طارئة. لو سمحت أغلق الخط واتصل على 9 9 7 الحين، أو توجّه لأقرب طوارئ.",
    },
    "goodbye": {
        _EN: "Thank you for calling. Take care. Goodbye!",
        _AR: "شكراً لاتصالك. في أمان الله.",
    },
    "goodbye_name": {
        _EN: "Thank you for calling, {name}. Take care. Goodbye!",
        _AR: "شكراً لاتصالك يا {name}. في أمان الله.",
    },
}


def phrase(key: str, language: Optional[Language], **values: Any) -> str:
    """One line in the caller's language (English until a language is chosen)."""
    return PHRASES[key][language or Language.ENGLISH].format(**values)
