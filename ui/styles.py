import streamlit as st
from core.connectors import auto_translate

TIERS = [
    {
        "badge": "NO RISK - ALL CLEAR",
        "color": "#34D399",
        "summary": "Healthy pancreas parenchyma with no concerning cystic lesions or biomarker elevation.",
        "action": "Routine annual surveillance; no invasive procedure indicated.",
        "patient_msg": "Great news! Your scan looks healthy and normal. Continue your routine yearly checkup.",
        "diet": "Balanced whole grains, fresh vegetables, 8 glasses of water daily, and low saturated fat.",
    },
    {
        "badge": "LOW RISK - ROUTINE WATCH",
        "color": "#FBBF24",
        "summary": "Small low-grade cyst detected; multimodal biomarkers remain within manageable watch range.",
        "action": "Schedule follow-up contrast MRI in 6 months per Kyoto consensus guidelines.",
        "patient_msg": "A small, calm cyst was found. Your doctor recommends a simple follow-up scan in 6 months.",
        "diet": "Small frequent low-fat meals, strong hydration, and strict avoidance of alcohol and smoking.",
    },
    {
        "badge": "HIGH RISK - SPECIALIST REVIEW",
        "color": "#FFB4AB",
        "summary": "High-risk cystic morphology, rapid growth velocity, or elevated serum biomarkers detected.",
        "action": "Immediate referral to Surgical Oncology for multidisciplinary tumor board review.",
        "patient_msg": "Your scan shows a spot that needs a specialist doctor's care soon. Please attend your scheduled visit.",
        "diet": "Easily digestible high-protein soft meals, zero alcohol/tobacco, and clinical nutritionist consult.",
    },
]

OFFLINE_LANG_FALLBACK = {
    "Telugu (తెలుగు)": {
        "Your Scan Result": "మీ స్కాన్ ఫలితం",
        "Personalized Pancreas-Friendly Nutrition Plan": "ఆరోగ్యకరమైన ఆహార ప్రణాళిక & జాగ్రత్తలు",
        "Government Health Scheme Eligibility": "ఆరోగ్యశ్రీ & ABDM ఆర్థిక సహాయ వివరాలు",
        "Great news! Your scan looks healthy and normal. Continue your routine yearly checkup.": "శుభవార్త! మీ స్కాన్ సాధారణంగా మరియు ఆరోగ్యంగా ఉంది. సంవత్సరానికి ఒకసారి సాధారణ పరీక్ష చేయించుకోండి.",
        "A small, calm cyst was found. Your doctor recommends a simple follow-up scan in 6 months.": "ఒక చిన్న సిస్ట్ గుర్తించబడింది. మీ డాక్టర్ 6 నెలల్లో మళ్లీ ఫాలో-అప్ స్కాన్ చేయించుకోవాలని సూచిస్తున్నారు.",
        "Your scan shows a spot that needs a specialist doctor's care soon. Please attend your scheduled visit.": "మీ స్కాన్‌లో నిపుణులైన డాక్టర్ పర్యవేక్షణ అవసరమైన మార్పు కనిపించింది. దయచేసి మీ తదుపరి అపాయింట్‌మెంట్‌కు తప్పక రండి.",
        "Balanced whole grains, fresh vegetables, 8 glasses of water daily, and low saturated fat.": "తృణధాన్యాలు, తాజా కూరగాయలు, రోజుకు 8 గ్లాసుల నీరు మరియు తక్కువ కొవ్వు ఉన్న ఆహారం తీసుకోండి.",
        "Small frequent low-fat meals, strong hydration, and strict avoidance of alcohol and smoking.": "తక్కువ కొవ్వు ఉన్న ఆహారాన్ని కొద్దికొద్దిగా తీసుకోండి, ఎక్కువ నీరు త్రాగండి, మద్యం మరియు ధూమపానం పూర్తిగా మానేయండి.",
        "Easily digestible high-protein soft meals, zero alcohol/tobacco, and clinical nutritionist consult.": "సులభంగా జీర్ణమయ్యే ప్రోటీన్ ఆహారం తీసుకోండి, మద్యం/పొగాకు మానేయండి మరియు డైటీషియన్‌ను సంప్రదించండి.",
    },
    "Hindi (हिन्दी)": {
        "Your Scan Result": "आपकी स्कैन रिपोर्ट",
        "Personalized Pancreas-Friendly Nutrition Plan": "व्यक्तिगत पोषण और आहार योजना",
        "Government Health Scheme Eligibility": "आयुष्मान भारत (ABDM) और वित्तीय सहायता",
        "Great news! Your scan looks healthy and normal. Continue your routine yearly checkup.": "अच्छी खबर! आपका स्कैन सामान्य और स्वस्थ है। अपनी वार्षिक जांच जारी रखें।",
        "A small, calm cyst was found. Your doctor recommends a simple follow-up scan in 6 months.": "एक छोटी सी सिस्ट पाई गई है। डॉक्टर 6 महीने में एक सामान्य फॉलो-अप स्कैन की सलाह देते हैं।",
        "Your scan shows a spot that needs a specialist doctor's care soon. Please attend your scheduled visit.": "आपके स्कैन में एक ऐसा हिस्सा दिखा है जिसे विशेषज्ञ डॉक्टर की जांच की आवश्यकता है। कृपया अपनी निर्धारित विज़िट पर जरूर जाएं।",
        "Balanced whole grains, fresh vegetables, 8 glasses of water daily, and low saturated fat.": "साबुत अनाज, ताजी सब्जियां, रोजाना 8 गिलास पानी और कम वसा वाला भोजन लें।",
        "Small frequent low-fat meals, strong hydration, and strict avoidance of alcohol and smoking.": "थोड़ा-थोड़ा कम वसा वाला भोजन लें, खूब पानी पिएं और शराब व धूम्रपान से पूरी तरह बचें।",
        "Easily digestible high-protein soft meals, zero alcohol/tobacco, and clinical nutritionist consult.": "आसानी से पचने वाला प्रोटीन युक्त भोजन लें, शराब/तंबाकू से बचें और आहार विशेषज्ञ से मिलें।",
    },
    "Tamil (தமிழ்)": {
        "Your Scan Result": "உங்கள் ஸ்கேன் முடிவு",
        "Personalized Pancreas-Friendly Nutrition Plan": "தனிப்பயனாக்கப்பட்ட உணவு மற்றும் ஊட்டச்சத்து திட்டம்",
        "Government Health Scheme Eligibility": "அரசு மருத்துவ காப்பீடு & ABDM உதவி",
        "Great news! Your scan looks healthy and normal. Continue your routine yearly checkup.": "நல்ல செய்தி! உங்கள் ஸ்கேன் ஆரோக்கியமாக உள்ளது. வருடாந்திர பரிசோதனையைத் தொடரவும்.",
        "A small, calm cyst was found. Your doctor recommends a simple follow-up scan in 6 months.": "ஒரு சிறிய நீர்க்கட்டி கண்டறியப்பட்டுள்ளது. 6 மாதங்களில் மீண்டும் ஸ்கேன் செய்ய மருத்துவர் பரிந்துரைக்கிறார்.",
        "Your scan shows a spot that needs a specialist doctor's care soon. Please attend your scheduled visit.": "உங்கள் ஸ்கேனில் சிறப்பு மருத்துவரின் கவனிப்பு தேவைப்படும் பகுதி உள்ளது. உங்கள் அடுத்த சந்திப்பிற்கு தவறாமல் செல்லவும்.",
        "Balanced whole grains, fresh vegetables, 8 glasses of water daily, and low saturated fat.": "முழு தானியங்கள், புதிய காய்கறிகள், தினமும் 8 டம்ளர் தண்ணீர் மற்றும் குறைந்த கொழுப்புள்ள உணவை எடுத்துக் கொள்ளுங்கள்.",
        "Small frequent low-fat meals, strong hydration, and strict avoidance of alcohol and smoking.": "குறைந்த கொழுப்புள்ள உணவை சிறிது சிறிதாக உண்ணுங்கள், நிறைய தண்ணீர் குடியுங்கள், மது மற்றும் புகையிலையைத் தவிர்க்கவும்.",
        "Easily digestible high-protein soft meals, zero alcohol/tobacco, and clinical nutritionist consult.": "எளிதில் ஜீரணமாகும் புரத உணவுகளை எடுத்துக் கொள்ளுங்கள், மது/புகையிலையைத் தவிர்த்து உணவியல் நிபுணரை அணுகவும்.",
    },
    "Kannada (ಕನ್ನಡ)": {
        "Your Scan Result": "ನಿಮ್ಮ ಸ್ಕ್ಯಾನ್ ಫಲಿತಾಂಶ",
        "Personalized Pancreas-Friendly Nutrition Plan": "ವೈಯಕ್ತಿಕ ಪೌಷ್ಟಿಕಾಂಶ ಮತ್ತು ಆಹಾರ ಯೋಜನೆ",
        "Government Health Scheme Eligibility": "ಆಯುಷ್ಮಾನ್ ಭಾರತ್ (ABDM) ಮತ್ತು ಆರ್ಥಿಕ ನೆರವು",
        "Great news! Your scan looks healthy and normal. Continue your routine yearly checkup.": "ಶುಭ ಸುದ್ದಿ! ನಿಮ್ಮ ಸ್ಕ್ಯಾನ್ ಸಾಮಾನ್ಯ ಮತ್ತು ಆರೋಗ್ಯಕರವಾಗಿದೆ. ವಾರ್ಷಿಕ ತಪಾಸಣೆಯನ್ನು ಮುಂದುವರಿಸಿ.",
        "A small, calm cyst was found. Your doctor recommends a simple follow-up scan in 6 months.": "ಒಂದು ಸಣ್ಣ ಸಿಸ್ಟ್ ಕಂಡುಬಂದಿದೆ. 6 ತಿಂಗಳಲ್ಲಿ ಮತ್ತೊಮ್ಮೆ ಫಾಲೋ-ಅಪ್ ಸ್ಕ್ಯಾನ್ ಮಾಡಿಸಲು ವೈದ್ಯರು ಸೂಚಿಸಿದ್ದಾರೆ.",
        "Your scan shows a spot that needs a specialist doctor's care soon. Please attend your scheduled visit.": "ನಿಮ್ಮ ಸ್ಕ್ಯಾನ್‌ನಲ್ಲಿ ತಜ್ಞ ವೈದ್ಯರ ಆರೈಕೆಯ ಅಗತ್ಯವಿರುವ ಬದಲಾವಣೆ ಕಂಡುಬಂದಿದೆ. ದಯವಿಟ್ಟು ನಿಗದಿತ ಭೇಟಿಗೆ ಹಾಜರಾಗಿ.",
        "Balanced whole grains, fresh vegetables, 8 glasses of water daily, and low saturated fat.": "ಧಾನ್ಯಗಳು, ತಾಜಾ ತರಕಾರಿಗಳು, ದಿನಕ್ಕೆ 8 ಗ್ಲಾಸ್ ನೀರು ಮತ್ತು ಕಡಿಮೆ ಕೊಬ್ಬಿನ ಆಹಾರ ಸೇವಿಸಿ.",
        "Small frequent low-fat meals, strong hydration, and strict avoidance of alcohol and smoking.": "ಕಡಿಮೆ ಕೊಬ್ಬಿನ ಆಹಾರವನ್ನು ಸ್ವಲ್ಪ ಸ್ವಲ್ಪವಾಗಿ ಸೇವಿಸಿ, ಹೆಚ್ಚು ನೀರು ಕುಡಿಯಿರಿ, ಮದ್ಯ ಮತ್ತು ಧೂಮಪಾನವನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ತ್ಯಜಿಸಿ.",
        "Easily digestible high-protein soft meals, zero alcohol/tobacco, and clinical nutritionist consult.": "ಸುಲಭವಾಗಿ ಜೀರ್ಣವಾಗುವ ಪ್ರೋಟೀನ್ ಆಹಾರ ಸೇವಿಸಿ, ಮದ್ಯ/ತಂಬಾಕು ತ್ಯಜಿಸಿ ಮತ್ತು ಆಹಾರ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
    },
    "Malayalam (മലയാളം)": {
        "Your Scan Result": "നിങ്ങളുടെ സ്കാൻ ഫലം",
        "Personalized Pancreas-Friendly Nutrition Plan": "വ്യക്തിഗത പോഷകാഹാര പദ്ധതി",
        "Government Health Scheme Eligibility": "ആയുഷ്മാൻ ഭാരത് (ABDM) & സാമ്പത്തിക സഹായം",
        "Great news! Your scan looks healthy and normal. Continue your routine yearly checkup.": "സന്തോഷവാർത്ത! നിങ്ങളുടെ സ്കാൻ സാധാരണവും ആരോഗ്യകരവുമാണ്. വാർഷിക പരിശോധന തുടരുക.",
        "A small, calm cyst was found. Your doctor recommends a simple follow-up scan in 6 months.": "ഒരു ചെറിയ സിസ്റ്റ് കണ്ടെത്തിയിട്ടുണ്ട്. 6 മാസത്തിനുള്ളിൽ ഒരു തുടർ സ്കാൻ ചെയ്യാൻ ഡോക്ടർ നിർദ്ദേശിക്കുന്നു.",
        "Your scan shows a spot that needs a specialist doctor's care soon. Please attend your scheduled visit.": "നിങ്ങളുടെ സ്കാനിൽ ഒരു സ്പെഷ്യലിസ്റ്റ് ഡോക്ടറുടെ ശ്രദ്ധ ആവശ്യമുള്ള ഭാഗം കാണുന്നു. നിശ്ചിത സന്ദർശനത്തിൽ തീർച്ചയായും പങ്കെടുക്കുക.",
        "Balanced whole grains, fresh vegetables, 8 glasses of water daily, and low saturated fat.": "ധാന്യങ്ങൾ, പച്ചക്കറികൾ, ദിവസവും 8 ഗ്ലാസ് വെള്ളം, കൊഴുപ്പ് കുറഞ്ഞ ഭക്ഷണം എന്നിവ കഴിക്കുക.",
        "Small frequent low-fat meals, strong hydration, and strict avoidance of alcohol and smoking.": "കൊഴുപ്പ് കുറഞ്ഞ ഭക്ഷണം കുറേശ്ശെയായി കഴിക്കുക, ധാരാളം വെള്ളം കുടിക്കുക, മദ്യവും പുകവലിയും പൂർണ്ണമായും ഒഴിവാക്കുക.",
        "Easily digestible high-protein soft meals, zero alcohol/tobacco, and clinical nutritionist consult.": "എളുപ്പത്തിൽ ദഹിക്കുന്ന പ്രോട്ടീൻ ഭക്ഷണം കഴിക്കുക, മദ്യം/പുകയില ഒഴിവാക്കുക, ഡയറ്റീഷ്യനെ കാണുക.",
    },
}


@st.cache_data(show_spinner=False)
def translate_ui_text(text: str, target_lang: str) -> str:
    if target_lang == "English" or not text.strip():
        return text
    translated = auto_translate(text, target_lang)
    if translated and translated.strip() != text.strip():
        return translated
    return OFFLINE_LANG_FALLBACK.get(target_lang, {}).get(text, text)


def apply_clinical_theme():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@600;700&family=Instrument+Sans:wght@400;500;600;700&family=Source+Code+Pro:wght@500&display=swap');

        html, body, [class*="css"] { font-family: 'Instrument Sans', sans-serif !important; color: #DFE3E8; }
        .stApp { background-color: #101418 !important; }
        .block-container { padding-top: 2.2rem !important; padding-bottom: 4.5rem !important; max-width: 1360px; }

        /* Left Sidebar (#181C20 + #3F4850 border) */
        section[data-testid="stSidebar"] {
            background-color: #181C20 !important;
            border-right: 1px solid #3F4850 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            display: flex !important;
            flex-direction: column !important;
            gap: 6px !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 10px 14px !important;
        }

        /* Top Clinical Suite Header */
        .top-bar {
            background-color: #181C20; border: 1px solid #3F4850; border-radius: 12px;
            padding: 16px 24px; margin-bottom: 24px; display: flex;
            justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;
        }
        .brand-left { display: flex; align-items: center; gap: 16px; }
        .brand-icon {
            width: 44px; height: 44px; border-radius: 8px; background-color: #3198DC;
            color: #001524; display: flex; align-items: center; justify-content: center;
            font-size: 22px; font-weight: 700; flex-shrink: 0;
        }
        .brand-title { font-family: 'Red Hat Display', sans-serif !important; font-size: 18px; font-weight: 600; color: #DFE3E8 !important; margin: 0; line-height: 1.3; }
        .brand-sub { font-size: 12px; color: #BFC7D2 !important; margin: 2px 0 0 0; }
        .live-badge {
            background-color: #064E3B; color: #A7F3D0 !important; border: 1px solid #34D399;
            padding: 5px 14px; border-radius: 9999px; font-size: 12px; font-weight: 600; white-space: nowrap;
        }

        /* Surface Cards (#1C2024 + #3F4850 border) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #1C2024 !important; border: 1px solid #3F4850 !important;
            border-radius: 16px !important; padding: 20px 22px !important;
        }

        /* Segmented Tabs (Sign In / Register Account) */
        div[data-baseweb="tab-list"] {
            background-color: #0A0F13 !important; border: 1px solid #3F4850 !important;
            border-radius: 12px !important; padding: 4px !important; gap: 4px !important;
        }
        button[data-baseweb="tab"] {
            border-radius: 8px !important; color: #BFC7D2 !important; font-weight: 600 !important;
            font-size: 14px !important; padding: 8px 16px !important; flex: 1 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #262A2F !important; color: #DFE3E8 !important; border: 1px solid #3F4850 !important;
        }
        div[data-baseweb="tab-highlight"] { display: none !important; }

        /* Role Selector Pills (Doctor / Patient / Admin) */
        div[role="radiogroup"] { display: grid !important; grid-template-columns: repeat(3, 1fr) !important; gap: 8px !important; width: 100% !important; }
        div[role="radiogroup"] > label {
            background-color: #181C20 !important; border: 1px solid #3F4850 !important; border-radius: 8px !important;
            padding: 10px 12px !important; margin: 0 !important; justify-content: center !important; cursor: pointer !important;
        }
        div[role="radiogroup"] > label:has(input:checked) {
            background-color: #2D4C66 !important; border-color: #93CCFF !important; color: #9DBCDA !important;
        }

        /* Compact 4-Column Appointment Time Slot Pills */
        div[data-testid="stVerticalBlockBorderWrapper"] div[role="radiogroup"] {
            grid-template-columns: repeat(4, 1fr) !important;
            gap: 6px !important;
        }

        /* Inputs & Selects (#0A0F13 lowest surface) */
        div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
            background-color: #0A0F13 !important; border: 1px solid #3F4850 !important;
            border-radius: 8px !important; min-height: 44px !important; color: #DFE3E8 !important;
        }
        div[data-baseweb="input"] input { font-family: 'Source Code Pro', monospace !important; font-size: 13px !important; color: #DFE3E8 !important; }
        div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within {
            border-color: #93CCFF !important; box-shadow: 0 0 0 1px #93CCFF !important;
        }

        /* Primary Submit Buttons (#3198DC container -> #93CCFF hover) */
        button[kind="primary"] {
            background-color: #3198DC !important; color: #001524 !important; border: none !important;
            border-radius: 8px !important; min-height: 44px !important; font-weight: 600 !important; font-size: 14px !important;
        }
        button[kind="primary"]:hover { background-color: #93CCFF !important; color: #003351 !important; }

        .status-banner { background-color: #1C2024; border: 1px solid #3F4850; border-radius: 12px; padding: 16px 18px; margin-bottom: 14px; }
        .kicker { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; color: #93CCFF; margin-bottom: 6px; }
        div[data-testid="stMetric"] { background-color: #1C2024; border: 1px solid #3F4850; padding: 12px 14px; border-radius: 12px; }

        .auth-footer {
            margin-top: 36px; padding-top: 16px; border-top: 1px solid #3F4850; display: flex;
            justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; font-size: 12px; color: #BFC7D2;
        }
        .auth-footer-mono { font-family: 'Source Code Pro', monospace; font-size: 13px; color: #89929B; }

        div[data-testid="stPopover"] { position: fixed !important; bottom: 24px !important; right: 28px !important; z-index: 99999 !important; width: auto !important; }
        div[data-testid="stPopover"] > button {
            background-color: #3198DC !important; color: #001524 !important; border: none !important;
            border-radius: 9999px !important; padding: 12px 22px !important; font-weight: 700 !important;
            font-size: 14px !important; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45) !important;
        }
    </style>
    """, unsafe_allow_html=True)