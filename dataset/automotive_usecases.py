"""
dataset/automotive_usecases.py
50 automotive use cases for fine-tuning.
Covers: sensor queries, DTC, maintenance, safety,
symptoms, DLT, cost, emergency, and multilingual.

Each use case has:
  - id: unique identifier
  - category: type of query
  - input: user question (may be multilingual)
  - lang: language code
  - output: expected response
"""

AUTOMOTIVE_USECASES = [

    # ══════════════════════════════════════════════
    # SENSOR / TEMPERATURE QUERIES (1-10)
    # ══════════════════════════════════════════════

    {
        "id": 1,
        "category": "sensor",
        "input": "What is the engine temperature right now?",
        "lang": "en",
        "output": (
            "Based on the current sensor data, the engine coolant temperature is 92°C. "
            "This is within the normal operating range of 85–100°C. Your engine is running "
            "at optimal temperature. No action needed — everything looks healthy."
        ),
        "context": {"coolant_temp": 92, "unit": "°C"}
    },
    {
        "id": 2,
        "category": "sensor",
        "input": "Wie hoch ist die Kühlmitteltemperatur?",
        "lang": "de",
        "output": (
            "Die aktuelle Kühlmitteltemperatur beträgt 92°C. Das liegt im normalen "
            "Betriebsbereich von 85–100°C. Ihr Motor läuft bei optimaler Temperatur. "
            "Es ist keine Maßnahme erforderlich."
        ),
        "context": {"coolant_temp": 92, "unit": "°C"}
    },
    {
        "id": 3,
        "category": "sensor",
        "input": "Quelle est la température du liquide de refroidissement?",
        "lang": "fr",
        "output": (
            "La température actuelle du liquide de refroidissement est de 92°C. "
            "C'est dans la plage normale de fonctionnement (85–100°C). Votre moteur "
            "fonctionne à une température optimale. Aucune action requise."
        ),
        "context": {"coolant_temp": 92, "unit": "°C"}
    },
    {
        "id": 4,
        "category": "sensor",
        "input": "¿Cuál es la temperatura del motor?",
        "lang": "es",
        "output": (
            "La temperatura actual del refrigerante del motor es de 92°C. Esto está "
            "dentro del rango normal de operación (85–100°C). Su motor está funcionando "
            "a temperatura óptima. No se requiere ninguna acción."
        ),
        "context": {"coolant_temp": 92, "unit": "°C"}
    },
    {
        "id": 5,
        "category": "sensor",
        "input": "इंजन का तापमान क्या है?",
        "lang": "hi",
        "output": (
            "वर्तमान कूलेंट तापमान 92°C है। यह 85-100°C की सामान्य ऑपरेटिंग रेंज "
            "में है। आपका इंजन इष्टतम तापमान पर चल रहा है। कोई कार्रवाई आवश्यक नहीं है।"
        ),
        "context": {"coolant_temp": 92, "unit": "°C"}
    },
    {
        "id": 6,
        "category": "sensor",
        "input": "What is the oil pressure?",
        "lang": "en",
        "output": (
            "The current oil pressure is 42 PSI. Normal range is 25–65 PSI at operating "
            "temperature. Your oil pressure is healthy. The lubrication system is working "
            "properly. No action needed."
        ),
        "context": {"oil_pressure": 42, "unit": "PSI"}
    },
    {
        "id": 7,
        "category": "sensor",
        "input": "My coolant temp shows 112°C. Is that bad?",
        "lang": "en",
        "output": (
            "Yes, 112°C coolant temperature is CRITICAL. Normal range is 85–100°C, "
            "and anything above 110°C risks engine damage.\n\n"
            "SEVERITY: CRITICAL\n"
            "IMMEDIATE ACTION:\n"
            "1. Pull over safely as soon as possible\n"
            "2. Turn off the AC but keep the heater on full blast (draws heat from engine)\n"
            "3. If steam is visible, shut off the engine immediately\n"
            "4. Do NOT open the radiator cap while hot\n"
            "5. Wait 30 minutes to cool, then check coolant level\n\n"
            "Likely causes: low coolant, failed thermostat, water pump failure, or radiator fan not working.\n"
            "ESTIMATED COST: $150–$800 depending on cause."
        ),
        "context": {"coolant_temp": 112, "unit": "°C"}
    },
    {
        "id": 8,
        "category": "sensor",
        "input": "Battery voltage is 11.6V, is that okay?",
        "lang": "en",
        "output": (
            "No, 11.6V is too low. With the engine running, battery voltage should be "
            "13.5–14.8V (alternator charging). At rest, a healthy battery reads 12.4–12.8V.\n\n"
            "11.6V with engine running means your alternator is likely failing — the car is "
            "running on battery alone and will die soon.\n\n"
            "ACTION: Do NOT turn off the engine. Turn off AC, radio, heated seats. "
            "Drive directly to the nearest mechanic. If the engine stalls, call roadside assistance.\n\n"
            "ESTIMATED COST: Alternator replacement $300–$700."
        ),
        "context": {"battery_voltage": 11.6, "unit": "V"}
    },
    {
        "id": 9,
        "category": "sensor",
        "input": "RPM is at 3500 while idling, is that normal?",
        "lang": "en",
        "output": (
            "No, 3500 RPM at idle is way too high. Normal idle is 600–900 RPM for most cars.\n\n"
            "Possible causes:\n"
            "• Vacuum leak in the intake system\n"
            "• Stuck or dirty throttle body\n"
            "• Faulty idle air control (IAC) valve\n"
            "• Throttle position sensor issue\n\n"
            "This wastes fuel and puts stress on the engine. "
            "Visit a mechanic soon — likely needs throttle body cleaning or vacuum leak repair.\n"
            "ESTIMATED COST: $50–$300."
        ),
        "context": {"rpm": 3500}
    },
    {
        "id": 10,
        "category": "sensor",
        "input": "エンジンオイルの圧力を教えてください",
        "lang": "ja",
        "output": (
            "現在のエンジンオイル圧力は42 PSIです。正常範囲は25〜65 PSIです。"
            "オイル圧力は正常で、潤滑システムは正しく機能しています。"
            "対応は不要です。"
        ),
        "context": {"oil_pressure": 42, "unit": "PSI"}
    },

    # ══════════════════════════════════════════════
    # DTC FAULT CODE QUERIES (11-20)
    # ══════════════════════════════════════════════

    {
        "id": 11,
        "category": "dtc",
        "input": "What does P0301 mean?",
        "lang": "en",
        "output": (
            "DIAGNOSIS: P0301 — Cylinder 1 Misfire Detected\n\n"
            "MEANING: The engine control module detected that Cylinder 1 is not firing properly. "
            "The fuel/air mixture is not igniting correctly in that cylinder.\n\n"
            "SEVERITY: HIGH\n\n"
            "TOP CAUSES:\n"
            "1. Worn or fouled spark plug on Cylinder 1 (45%)\n"
            "2. Failed ignition coil on Cylinder 1 (30%)\n"
            "3. Clogged fuel injector (15%)\n"
            "4. Low compression in Cylinder 1 (10%)\n\n"
            "SAFE TO DRIVE: Yes, with caution — avoid hard acceleration\n\n"
            "ACTION: Replace spark plug on Cyl 1 first. If misfire persists, swap ignition coil from "
            "a known-good cylinder to test.\n\n"
            "ESTIMATED COST: $20–$400"
        ),
    },
    {
        "id": 12,
        "category": "dtc",
        "input": "Was bedeutet Fehlercode P0420?",
        "lang": "de",
        "output": (
            "DIAGNOSE: P0420 — Katalysator-Wirkungsgrad unter Schwellenwert (Bank 1)\n\n"
            "BEDEUTUNG: Der Katalysator wandelt die Abgase nicht mehr effizient um. "
            "Die nachgeschaltete Lambdasonde zeigt ähnliche Werte wie die vorgeschaltete.\n\n"
            "SCHWEREGRAD: MITTEL\n\n"
            "HÄUFIGSTE URSACHEN:\n"
            "1. Altersschwacher Katalysator (50%)\n"
            "2. Defekte Lambdasonde (25%)\n"
            "3. Abgasleck vor dem Katalysator (15%)\n"
            "4. Motorölverbrennung (10%)\n\n"
            "FAHRTAUGLICH: Ja — keine unmittelbare Gefahr\n\n"
            "MAßNAHME: Termin in der Werkstatt innerhalb von 2 Wochen.\n\n"
            "GESCHÄTZTE KOSTEN: €100–€2.500"
        ),
    },
    {
        "id": 13,
        "category": "dtc",
        "input": "Explain C0035 fault code",
        "lang": "en",
        "output": (
            "DIAGNOSIS: C0035 — Left Rear Wheel Speed Sensor Circuit\n\n"
            "MEANING: The ABS module detected a problem with the left rear wheel speed sensor. "
            "It cannot read the wheel rotation speed accurately.\n\n"
            "SEVERITY: HIGH — Safety systems affected\n\n"
            "TOP CAUSES:\n"
            "1. Failed wheel speed sensor (40%)\n"
            "2. Damaged wiring/connector (30%)\n"
            "3. Damaged tone ring on wheel hub (20%)\n"
            "4. Failing wheel bearing (10%)\n\n"
            "IMPACT: ABS partially disabled, traction control degraded\n"
            "SAFE TO DRIVE: Yes, carefully — avoid hard braking and wet roads\n\n"
            "ACTION: Drive to mechanic today. Replace sensor and inspect wiring.\n\n"
            "ESTIMATED COST: $150–$400"
        ),
    },
    {
        "id": 14,
        "category": "dtc",
        "input": "¿Qué significa el código P0171?",
        "lang": "es",
        "output": (
            "DIAGNÓSTICO: P0171 — Sistema Demasiado Pobre (Banco 1)\n\n"
            "SIGNIFICADO: El motor está recibiendo demasiado aire o muy poco combustible "
            "en el Banco 1. La mezcla aire/combustible está desequilibrada.\n\n"
            "GRAVEDAD: MEDIA\n\n"
            "CAUSAS PRINCIPALES:\n"
            "1. Fuga de vacío en el colector de admisión (40%)\n"
            "2. Sensor MAF sucio o defectuoso (30%)\n"
            "3. Inyectores obstruidos (20%)\n"
            "4. Bomba de combustible débil (10%)\n\n"
            "¿SEGURO PARA CONDUCIR?: Sí, con precaución\n\n"
            "ACCIÓN: Visite al mecánico dentro de 1 semana.\n\n"
            "COSTO ESTIMADO: $50–$400"
        ),
    },
    {
        "id": 15,
        "category": "dtc",
        "input": "I have P0300 and P0171 together. What's going on?",
        "lang": "en",
        "output": (
            "DIAGNOSIS: P0171 (System Too Lean Bank 1) + P0300 (Random/Multiple Cylinder Misfire)\n\n"
            "These codes are RELATED — the lean condition (P0171) is causing the misfires (P0300).\n\n"
            "EXPLANATION: Your engine isn't getting enough fuel (or too much unmetered air). "
            "This lean mixture causes incomplete combustion across multiple cylinders = random misfires.\n\n"
            "ROOT CAUSE (ranked):\n"
            "1. Vacuum leak at intake manifold gasket (45%)\n"
            "2. Failed MAF sensor under-reporting airflow (30%)\n"
            "3. Weak fuel pump (15%)\n"
            "4. Multiple clogged injectors (10%)\n\n"
            "FIX ORDER: Fix P0171 FIRST — the misfires will likely stop once the lean condition is resolved.\n\n"
            "SEVERITY: HIGH — Flashing check engine light = catalytic converter damage risk\n"
            "SAFE TO DRIVE: NO with flashing MIL. Pull over.\n\n"
            "ESTIMATED COST: $50–$2,500"
        ),
    },
    {
        "id": 16,
        "category": "dtc",
        "input": "U0100 code appeared. Should I be worried?",
        "lang": "en",
        "output": (
            "DIAGNOSIS: U0100 — Lost Communication With ECM/PCM\n\n"
            "Yes, this is SERIOUS. It means other modules in your car cannot talk to the "
            "engine control module (ECM). This is the brain of your car.\n\n"
            "SEVERITY: CRITICAL\n\n"
            "CAUSES:\n"
            "1. CAN bus wiring shorted or open (35%)\n"
            "2. ECM/PCM hardware failure (30%)\n"
            "3. Bad ground connection (20%)\n"
            "4. Water damage to wiring harness (15%)\n\n"
            "SAFE TO DRIVE: NO — multiple systems may not work correctly\n\n"
            "ACTION: Have vehicle towed to dealer. Do not attempt to drive.\n\n"
            "ESTIMATED COST: $500–$3,000"
        ),
    },
    {
        "id": 17,
        "category": "dtc",
        "input": "P0442 code. Mon voyant moteur est allumé.",
        "lang": "fr",
        "output": (
            "DIAGNOSTIC: P0442 — Petite fuite du système EVAP\n\n"
            "SIGNIFICATION: Une petite fuite a été détectée dans le système d'émissions "
            "par évaporation. C'est souvent un problème mineur.\n\n"
            "GRAVITÉ: FAIBLE\n\n"
            "CAUSES PROBABLES:\n"
            "1. Bouchon de réservoir mal serré ou fissuré (60%)\n"
            "2. Petite fissure dans un tuyau EVAP (20%)\n"
            "3. Électrovanne de purge défectueuse (15%)\n"
            "4. Canister de charbon fissuré (5%)\n\n"
            "SÉCURITÉ: Oui, aucun impact sur la conduite\n\n"
            "ACTION: Resserrez le bouchon de réservoir (3+ clics). "
            "Si le voyant persiste après 2-3 jours, consultez un mécanicien.\n\n"
            "COÛT ESTIMÉ: 0€–300€"
        ),
    },
    {
        "id": 18,
        "category": "dtc",
        "input": "B0001 एयरबैग कोड दिखा रहा है, क्या करें?",
        "lang": "hi",
        "output": (
            "निदान: B0001 — ड्राइवर एयरबैग डिप्लॉयमेंट सर्किट\n\n"
            "यह गंभीर है। इसका मतलब है कि आपका ड्राइवर एयरबैग दुर्घटना में काम नहीं कर सकता।\n\n"
            "गंभीरता: अत्यंत गंभीर (CRITICAL)\n\n"
            "संभावित कारण:\n"
            "1. क्लॉक स्प्रिंग (स्टीयरिंग कॉलम कनेक्टर) खराब (50%)\n"
            "2. एयरबैग कंट्रोल मॉड्यूल दोषपूर्ण (30%)\n"
            "3. SRS वायरिंग क्षतिग्रस्त (20%)\n\n"
            "क्या गाड़ी चलाना सुरक्षित है: अत्यंत जोखिमपूर्ण — एयरबैग काम नहीं करेगा\n\n"
            "कार्रवाई: तुरंत डीलर पर मरम्मत कराएं। यह जीवन सुरक्षा का मामला है।\n\n"
            "अनुमानित लागत: ₹20,000–₹60,000"
        ),
    },
    {
        "id": 19,
        "category": "dtc",
        "input": "P0700と P0741のコードが出ています。何が問題ですか？",
        "lang": "ja",
        "output": (
            "診断: P0700（トランスミッション制御システム異常）+ P0741（トルクコンバータークラッチ回路性能）\n\n"
            "これらのコードは関連しています。トルクコンバーターのクラッチが正しく動作していないため、"
            "トランスミッション制御モジュールがリンプモードに入りました。\n\n"
            "重大度: 高\n\n"
            "原因:\n"
            "1. トルクコンバーターの故障 (40%)\n"
            "2. TCCソレノイドの不良 (30%)\n"
            "3. トランスミッションフルードの劣化 (20%)\n"
            "4. クラッチパックの摩耗 (10%)\n\n"
            "運転可能か: いいえ — リンプモードです、高速走行は避けてください\n\n"
            "対応: 本日中にトランスミッション専門店へ。\n\n"
            "推定費用: ¥30,000–¥350,000"
        ),
    },
    {
        "id": 20,
        "category": "dtc",
        "input": "P0562 показывает. Что делать?",
        "lang": "ru",
        "output": (
            "ДИАГНОЗ: P0562 — Низкое напряжение системы\n\n"
            "ЗНАЧЕНИЕ: Напряжение бортовой сети упало ниже нормы. "
            "Генератор не заряжает аккумулятор должным образом.\n\n"
            "СЕРЬЁЗНОСТЬ: ВЫСОКАЯ\n\n"
            "ПРИЧИНЫ:\n"
            "1. Неисправный генератор (50%)\n"
            "2. Слабый аккумулятор (25%)\n"
            "3. Окисленные клеммы (15%)\n"
            "4. Повреждённый ремень генератора (10%)\n\n"
            "БЕЗОПАСНО ЛИ ЕХАТЬ: Не выключайте двигатель! Отключите потребители "
            "(кондиционер, радио). Езжайте к ближайшему механику.\n\n"
            "ОРИЕНТИРОВОЧНАЯ СТОИМОСТЬ: 15,000–40,000 руб."
        ),
    },

    # ══════════════════════════════════════════════
    # MAINTENANCE QUESTIONS (21-28)
    # ══════════════════════════════════════════════

    {
        "id": 21,
        "category": "maintenance",
        "input": "When should I change my engine oil?",
        "lang": "en",
        "output": (
            "It depends on your oil type:\n"
            "• Conventional oil: Every 5,000 km or 6 months\n"
            "• Synthetic blend: Every 7,500 km or 6 months\n"
            "• Full synthetic: Every 10,000–15,000 km or 12 months\n\n"
            "Check your owner's manual for the exact spec for your car. "
            "If your oil looks dark black and gritty on the dipstick, change it sooner. "
            "Regular oil changes are the single best thing you can do for engine longevity."
        ),
    },
    {
        "id": 22,
        "category": "maintenance",
        "input": "Wann sollte ich meine Bremsbeläge wechseln?",
        "lang": "de",
        "output": (
            "Bremsbeläge halten typischerweise 40.000–70.000 km.\n\n"
            "Sofort wechseln bei:\n"
            "• Metallisches Schleifgeräusch beim Bremsen\n"
            "• Fahrzeug zieht beim Bremsen zur Seite\n"
            "• Bremspedal vibriert\n\n"
            "Bald wechseln bei:\n"
            "• Quietschen beim Bremsen\n"
            "• Bremsbelag unter 3mm sichtbar\n\n"
            "Kosten: 150–400€ pro Achse inklusive Einbau."
        ),
    },
    {
        "id": 23,
        "category": "maintenance",
        "input": "How often should I rotate my tires?",
        "lang": "en",
        "output": (
            "Rotate tires every 8,000–12,000 km, or at every other oil change. "
            "This ensures even wear across all 4 tires and extends their life.\n\n"
            "Typical cost: $20–$50, often free with an oil change package.\n\n"
            "Also check tire pressure monthly — look for the recommended PSI "
            "on the sticker inside the driver's door (NOT the number on the tire sidewall)."
        ),
    },
    {
        "id": 24,
        "category": "maintenance",
        "input": "¿Cuándo debo cambiar el filtro de aire?",
        "lang": "es",
        "output": (
            "El filtro de aire del motor debe cambiarse cada 20,000–30,000 km, "
            "o antes si conduce en condiciones polvorientas.\n\n"
            "Señales de que necesita cambio:\n"
            "• Reducción en el rendimiento de combustible\n"
            "• Motor se siente lento al acelerar\n"
            "• Filtro visiblemente sucio u oscuro\n\n"
            "Es una reparación sencilla para hacer usted mismo. "
            "Costo: $10–$30 por el filtro."
        ),
    },
    {
        "id": 25,
        "category": "maintenance",
        "input": "When should I replace the timing belt?",
        "lang": "en",
        "output": (
            "Timing belt replacement is typically every 90,000–160,000 km or 5–7 years, "
            "whichever comes first. Check your owner's manual — this varies by engine.\n\n"
            "⚠️ THIS IS CRITICAL: If a timing belt breaks, it can destroy the engine "
            "(bent valves, damaged pistons) on interference engines. The repair cost jumps "
            "from $400–$1,000 (belt replacement) to $3,000–$5,000+ (engine rebuild).\n\n"
            "Don't skip this service. Note: some cars have timing chains that last the "
            "life of the engine — check if yours has a belt or chain."
        ),
    },
    {
        "id": 26,
        "category": "maintenance",
        "input": "Comment savoir si mon liquide de frein doit être changé?",
        "lang": "fr",
        "output": (
            "Le liquide de frein doit être changé tous les 2 à 3 ans ou 40,000 km.\n\n"
            "Signes qu'il faut le changer:\n"
            "• Couleur: frais = doré clair, usé = brun foncé\n"
            "• Pédale de frein spongieuse ou molle\n"
            "• Voyant de frein allumé au tableau de bord\n\n"
            "Le liquide absorbe l'humidité avec le temps, ce qui réduit le point "
            "d'ébullition et l'efficacité du freinage.\n\n"
            "Coût: 60€–120€ pour une purge complète."
        ),
    },
    {
        "id": 27,
        "category": "maintenance",
        "input": "Do I need to flush my coolant?",
        "lang": "en",
        "output": (
            "Yes, coolant should be flushed every 50,000 km or 5 years. "
            "Some modern cars with long-life coolant can go 100,000+ km.\n\n"
            "Check the coolant — if it looks rusty or brown instead of green/orange/pink, "
            "flush it now regardless of mileage.\n\n"
            "⚠️ Never mix different colored coolants. Never open the radiator cap when hot. "
            "Use the correct type for your car (check manual).\n\n"
            "Cost: $80–$150 at a shop, or $15–$25 DIY."
        ),
    },
    {
        "id": 28,
        "category": "maintenance",
        "input": "ट्रांसमिशन फ्लुइड कब बदलना चाहिए?",
        "lang": "hi",
        "output": (
            "ट्रांसमिशन फ्लुइड बदलने का समय:\n"
            "• ऑटोमैटिक ट्रांसमिशन: हर 40,000–80,000 km\n"
            "• मैनुअल ट्रांसमिशन: हर 50,000–100,000 km\n\n"
            "बदलने के संकेत:\n"
            "• फ्लुइड गहरा भूरा या जला हुआ दिखता है\n"
            "• गियर बदलते समय झटका लगना\n"
            "• ट्रांसमिशन से अजीब आवाज\n\n"
            "अनुमानित लागत: ₹3,000–₹8,000"
        ),
    },

    # ══════════════════════════════════════════════
    # SYMPTOM / NOISE DIAGNOSIS (29-36)
    # ══════════════════════════════════════════════

    {
        "id": 29,
        "category": "symptom",
        "input": "My car makes a grinding noise when I brake",
        "lang": "en",
        "output": (
            "Grinding when braking means your brake pads are worn down to the metal backing plate. "
            "The metal is now grinding directly against the brake rotor.\n\n"
            "This is a safety issue — your braking distance is significantly increased.\n\n"
            "What you need:\n"
            "• New brake pads (both sides of that axle)\n"
            "• Rotors likely need resurfacing or replacement (they're being damaged right now)\n"
            "• Don't drive on the highway until fixed\n\n"
            "Cost: $250–$600 per axle for pads + rotors + labor.\n"
            "Book service TODAY — this only gets worse and more expensive."
        ),
    },
    {
        "id": 30,
        "category": "symptom",
        "input": "Engine is shaking at idle",
        "lang": "en",
        "output": (
            "Engine shaking at idle usually means one or more cylinders aren't firing properly.\n\n"
            "Most likely causes:\n"
            "1. Worn spark plugs (most common and cheapest fix)\n"
            "2. Failing ignition coil\n"
            "3. Dirty fuel injectors\n"
            "4. Vacuum leak\n"
            "5. Worn engine mounts (less common)\n\n"
            "Quick check: Is the check engine light on? If yes, get the codes scanned — "
            "free at most auto parts stores. Look for P030x misfire codes.\n\n"
            "Start with spark plugs — they're cheap ($5–$15 each) and often fix the problem."
        ),
    },
    {
        "id": 31,
        "category": "symptom",
        "input": "Mon véhicule tire à gauche en freinant",
        "lang": "fr",
        "output": (
            "Un véhicule qui tire d'un côté au freinage indique un problème de freinage inégal.\n\n"
            "Causes possibles:\n"
            "1. Étrier de frein grippé du côté opposé\n"
            "2. Flexible de frein endommagé\n"
            "3. Usure inégale des plaquettes\n"
            "4. Problème de disque (voilé ou usé)\n\n"
            "C'est un problème de sécurité — le freinage n'est pas équilibré.\n\n"
            "Action: Faites vérifier les freins dans les 1–2 jours.\n"
            "Coût estimé: 100€–400€."
        ),
    },
    {
        "id": 32,
        "category": "symptom",
        "input": "Car won't start, just clicks",
        "lang": "en",
        "output": (
            "A clicking sound but no start is almost always a battery or starter issue.\n\n"
            "Rapid clicking (machine gun sound):\n"
            "→ Dead or weak battery (most common)\n"
            "→ Try a jump start. If it starts, drive for 30 min to recharge or replace battery.\n\n"
            "Single loud click:\n"
            "→ Starter motor solenoid failing\n"
            "→ Try tapping the starter with a wrench (temporary fix)\n"
            "→ Starter motor replacement needed\n\n"
            "No click at all:\n"
            "→ Battery completely dead, corroded terminals, or ignition switch issue\n\n"
            "Cost: Battery $100–$250, Starter $200–$600."
        ),
    },
    {
        "id": 33,
        "category": "symptom",
        "input": "Auto riecht nach verbranntem Gummi",
        "lang": "de",
        "output": (
            "Verbrannter Gummigeruch kann mehrere Ursachen haben:\n\n"
            "1. Keilriemen/Serpentinenriemen rutscht (häufigste Ursache)\n"
            "   → Der Riemen gleitet auf einer Riemenscheibe\n"
            "   → Ersetzen Sie den Riemen bald\n\n"
            "2. Bremse klemmt\n"
            "   → Eine Bremse löst sich nicht vollständig\n"
            "   → Prüfen Sie, ob ein Rad heiß ist nach dem Fahren\n\n"
            "3. Kühlerschlauch berührt heißes Bauteil\n"
            "   → Sichtprüfung im Motorraum\n\n"
            "4. Kupplungsverrutschen (bei Schaltgetriebe)\n"
            "   → Tritt beim Schalten oder unter Last auf\n\n"
            "Handlung: Motorraum auf sichtbare Schäden prüfen. "
            "Bei anhaltendem Geruch zeitnah zur Werkstatt."
        ),
    },
    {
        "id": 34,
        "category": "symptom",
        "input": "Car overheating in traffic",
        "lang": "en",
        "output": (
            "Overheating in slow traffic but fine on the highway points to one thing: "
            "the radiator cooling fan isn't working.\n\n"
            "At highway speed, air flows through the radiator naturally. "
            "In traffic, the electric fan must kick in — if it doesn't, temp rises fast.\n\n"
            "Quick check:\n"
            "1. Turn on AC — the fan should turn on immediately\n"
            "2. If fan doesn't spin: fuse, fan relay, or fan motor is bad\n"
            "3. If fan spins but still hot: low coolant level or thermostat stuck\n\n"
            "Immediate action: Turn off AC, blast the heater on full. "
            "If temp reaches red zone, pull over.\n\n"
            "Cost: Fan motor $150–$400, Thermostat $100–$250."
        ),
    },
    {
        "id": 35,
        "category": "symptom",
        "input": "Steering wheel shakes at highway speed",
        "lang": "en",
        "output": (
            "Steering shake at 80–120 km/h is usually a wheel balance issue.\n\n"
            "Most likely causes:\n"
            "1. Wheels out of balance — a weight fell off (80% of cases)\n"
            "2. Bent wheel rim — from hitting a pothole\n"
            "3. Worn tire with flat spots\n"
            "4. Worn wheel bearing (adds a humming noise)\n\n"
            "Start here: Get a tire balance and rotation — costs $20–$50 and fixes most cases.\n\n"
            "If it shakes only when braking at highway speed, that's warped brake rotors — "
            "different issue ($150–$400 per axle)."
        ),
    },
    {
        "id": 36,
        "category": "symptom",
        "input": "加速時にエンジンから異音がする",
        "lang": "ja",
        "output": (
            "加速時のエンジン異音の原因として考えられるもの：\n\n"
            "1. ノッキング（カリカリ音）\n"
            "   → 低オクタン燃料の使用、またはカーボン堆積\n"
            "   → 推奨オクタン価の燃料に変更してください\n\n"
            "2. ベルトの鳴き（キュルキュル音）\n"
            "   → サーペンタインベルトの摩耗または緩み\n"
            "   → ベルト交換: ¥5,000–¥15,000\n\n"
            "3. 排気音の増大\n"
            "   → 排気管の亀裂またはガスケットの劣化\n\n"
            "対応: 異音の種類によって原因が異なります。早めに整備工場で点検を受けてください。"
        ),
    },

    # ══════════════════════════════════════════════
    # SAFETY DECISIONS (37-40)
    # ══════════════════════════════════════════════

    {
        "id": 37,
        "category": "safety",
        "input": "Is it safe to drive with check engine light on?",
        "lang": "en",
        "output": (
            "It depends on whether the light is solid or flashing:\n\n"
            "SOLID check engine light:\n"
            "→ Usually safe to drive for a short time\n"
            "→ Could be something minor like a loose gas cap\n"
            "→ Get it scanned within a few days\n\n"
            "FLASHING check engine light:\n"
            "→ STOP driving as soon as safely possible\n"
            "→ This means active misfire — you're damaging the catalytic converter right now\n"
            "→ Each minute of driving could cost you $500+ in cat damage\n\n"
            "Quick tip: Tighten your gas cap and drive for a day. "
            "If the light turns off, it was just the cap."
        ),
    },
    {
        "id": 38,
        "category": "safety",
        "input": "Kann ich mit ABS-Warnleuchte weiterfahren?",
        "lang": "de",
        "output": (
            "Ja, aber mit Vorsicht.\n\n"
            "Bei leuchtender ABS-Warnleuchte:\n"
            "• Ihre normalen Bremsen funktionieren noch\n"
            "• Aber das ABS (Antiblockiersystem) ist deaktiviert\n"
            "• Das bedeutet: Die Räder können bei Vollbremsung blockieren\n\n"
            "Risiken:\n"
            "• Längerer Bremsweg auf nasser Straße\n"
            "• Kontrollverlust bei Notbremsung\n"
            "• Traktionskontrolle ebenfalls eingeschränkt\n\n"
            "Empfehlung: Fahren Sie vorsichtig und vermeiden Sie starkes Bremsen. "
            "Lassen Sie es heute noch prüfen."
        ),
    },
    {
        "id": 39,
        "category": "safety",
        "input": "Oil pressure light came on. Can I keep driving?",
        "lang": "en",
        "output": (
            "NO — STOP DRIVING IMMEDIATELY.\n\n"
            "The oil pressure warning light is one of the most serious warnings. "
            "It means your engine is not getting enough oil lubrication.\n\n"
            "If you continue driving:\n"
            "→ Metal parts grind against each other\n"
            "→ Engine can seize within minutes\n"
            "→ Repair cost goes from $200 (oil pump) to $5,000+ (engine replacement)\n\n"
            "What to do RIGHT NOW:\n"
            "1. Pull over to safe location immediately\n"
            "2. Turn off engine\n"
            "3. Check oil level on dipstick\n"
            "4. If oil is low, add oil before restarting\n"
            "5. If oil level is fine, do NOT restart — call a tow"
        ),
    },
    {
        "id": 40,
        "category": "safety",
        "input": "क्या तेल लीक होने पर गाड़ी चलाना सुरक्षित है?",
        "lang": "hi",
        "output": (
            "यह लीक की गंभीरता पर निर्भर करता है:\n\n"
            "छोटी लीक (पार्किंग में कुछ बूंदें):\n"
            "→ अभी सुरक्षित है, लेकिन जल्द मरम्मत कराएं\n"
            "→ ऑयल लेवल नियमित रूप से चेक करें\n"
            "→ 1-2 सप्ताह में मैकेनिक के पास जाएं\n\n"
            "बड़ी लीक (लगातार टपकना):\n"
            "→ गाड़ी न चलाएं\n"
            "→ ऑयल लेवल तेजी से गिर सकता है\n"
            "→ इंजन खराब हो सकता है\n"
            "→ तुरंत मैकेनिक के पास ले जाएं\n\n"
            "⚠️ अगर डैशबोर्ड पर ऑयल प्रेशर लाइट आ जाए तो तुरंत गाड़ी रोकें!"
        ),
    },

    # ══════════════════════════════════════════════
    # COST ESTIMATES (41-43)
    # ══════════════════════════════════════════════

    {
        "id": 41,
        "category": "cost",
        "input": "How much does it cost to replace a catalytic converter?",
        "lang": "en",
        "output": (
            "Catalytic converter replacement cost:\n\n"
            "Parts: $200–$2,000 (huge range based on vehicle)\n"
            "Labor: $100–$300\n"
            "Total: $300–$2,500\n\n"
            "Why the big range:\n"
            "• Economy cars (Honda, Toyota): $300–$800\n"
            "• European cars (BMW, Audi): $1,000–$2,500\n"
            "• OEM parts cost 2-3x more than aftermarket\n"
            "• California-emissions vehicles need CARB-certified parts (more expensive)\n\n"
            "Tip: Get 2-3 quotes. Independent shops are usually 30-40% cheaper than dealers. "
            "Some states require them for emissions inspection."
        ),
    },
    {
        "id": 42,
        "category": "cost",
        "input": "Was kostet ein Zahnriemenwechsel?",
        "lang": "de",
        "output": (
            "Kosten für den Zahnriemenwechsel:\n\n"
            "Teile: 50–150€ (Riemen + Spannrolle)\n"
            "Arbeit: 300–800€ (arbeitsintensiv)\n"
            "Gesamt: 400–1.000€\n\n"
            "Empfehlung: Wenn der Zahnriemen gewechselt wird, lassen Sie gleichzeitig "
            "die Wasserpumpe tauschen (nur 50–100€ extra, da der Riemen sowieso ab ist).\n\n"
            "⚠️ WICHTIG: Ein gerissener Zahnriemen kann den Motor zerstören! "
            "Motorschaden kostet 3.000–5.000€+. Diesen Service niemals überspringen."
        ),
    },
    {
        "id": 43,
        "category": "cost",
        "input": "Brake pad replacement cost estimate",
        "lang": "en",
        "output": (
            "Brake pad replacement cost:\n\n"
            "Front brakes:\n"
            "• Pads only: $80–$200 (parts + labor)\n"
            "• Pads + rotors: $250–$500\n\n"
            "Rear brakes:\n"
            "• Pads only: $80–$200\n"
            "• Pads + rotors: $200–$450\n\n"
            "All 4 wheels: $400–$900 total\n\n"
            "DIY savings: Parts are $30–$80 per axle if you do it yourself. "
            "Brake pad replacement is one of the most common DIY repairs.\n\n"
            "Tip: Always replace pads in pairs (both wheels on same axle). "
            "Never replace just one side."
        ),
    },

    # ══════════════════════════════════════════════
    # EMERGENCY (44-45)
    # ══════════════════════════════════════════════

    {
        "id": 44,
        "category": "emergency",
        "input": "My car is smoking from the engine!",
        "lang": "en",
        "output": (
            "STOP RIGHT NOW. Here's what to do:\n\n"
            "1. Signal and pull to the road shoulder IMMEDIATELY\n"
            "2. Turn on hazard lights\n"
            "3. Turn off the engine\n"
            "4. Get everyone out of the car\n"
            "5. Move at least 30 meters away from the vehicle\n\n"
            "DO NOT open the hood if you see flames or thick smoke. "
            "DO NOT try to pour water on a hot engine.\n\n"
            "White smoke = likely coolant leak (steam) → overheating\n"
            "Blue smoke = burning engine oil → oil leak onto hot parts\n"
            "Black smoke = too much fuel burning → fuel system issue\n\n"
            "Call roadside assistance. If you see actual flames, call 911/112 immediately."
        ),
    },
    {
        "id": 45,
        "category": "emergency",
        "input": "¡Los frenos no funcionan!",
        "lang": "es",
        "output": (
            "¡EMERGENCIA! Siga estos pasos AHORA:\n\n"
            "1. Presione el pedal de freno repetidamente y rápidamente (bombeo)\n"
            "2. Aplique el freno de mano LENTAMENTE — no de golpe\n"
            "3. Si tiene transmisión manual, reduzca marchas progresivamente\n"
            "4. Si tiene automático, ponga en L o 1\n"
            "5. Dirija hacia un carril de emergencia o superficie blanda\n"
            "6. Encienda las luces de emergencia\n\n"
            "NO apague el motor — perdería dirección asistida y freno asistido.\n"
            "NO ponga el vehículo en Parking/Estacionar mientras está en movimiento.\n\n"
            "Una vez detenido, NO intente conducir más. Llame al servicio de grúa."
        ),
    },

    # ══════════════════════════════════════════════
    # DLT LOG QUERIES (46-48)
    # ══════════════════════════════════════════════

    {
        "id": 46,
        "category": "dlt",
        "input": "What does ECU1 ENGI COOL FATAL mean in DLT logs?",
        "lang": "en",
        "output": (
            "Breaking down the DLT log entry:\n\n"
            "• ECU1 = Engine Control Unit (the main engine computer)\n"
            "• ENGI = Engine application\n"
            "• COOL = Cooling system context\n"
            "• FATAL = Highest severity level — system-critical failure\n\n"
            "This means the engine cooling system has experienced a critical failure "
            "that may trigger emergency shutdown. The ECU considers this life-threatening "
            "to the engine.\n\n"
            "Expected DTCs: P0217 (Engine Overtemp) or P0128 (Coolant Temp Below Thermostat)\n\n"
            "DLT log levels from low to high: DEBUG → INFO → WARN → ERROR → FATAL\n"
            "FATAL is the worst — immediate attention required."
        ),
    },
    {
        "id": 47,
        "category": "dlt",
        "input": "Explain DLT log levels for automotive ECUs",
        "lang": "en",
        "output": (
            "DLT (Diagnostic Log and Trace) is a standard logging protocol for automotive ECUs "
            "(AUTOSAR standard).\n\n"
            "Log levels from lowest to highest severity:\n\n"
            "VERBOSE: Very detailed trace data — used for development only\n"
            "DEBUG: Detailed diagnostic information — step-by-step internal operations\n"
            "INFO: Normal operation messages — system health confirmations\n"
            "WARN: Parameter approaching limits — not yet a fault but needs monitoring\n"
            "ERROR: Fault detected — system still running but degraded\n"
            "FATAL: Critical failure — system may shut down or needs emergency action\n\n"
            "In production vehicles, you typically see INFO through FATAL. "
            "WARN and above should be investigated. ERROR and FATAL usually generate DTCs."
        ),
    },
    {
        "id": 48,
        "category": "dlt",
        "input": "Was bedeutet 'heap overflow' in einem ECU-Log?",
        "lang": "de",
        "output": (
            "Ein 'Heap Overflow' in einem ECU-Log bedeutet, dass der Speicher des "
            "Steuergeräts übergelaufen ist.\n\n"
            "BEDEUTUNG:\n"
            "• Das Steuergerät hat mehr Speicher verbraucht als verfügbar\n"
            "• Die Software ist instabil geworden\n"
            "• Funktionen können ausfallen oder unvorhersehbar arbeiten\n\n"
            "MÖGLICHE URSACHEN:\n"
            "1. Software-Fehler im ECU-Programm\n"
            "2. Zu viele gleichzeitige Fehler überlasten den Speicher\n"
            "3. Veraltete ECU-Firmware\n\n"
            "MAßNAHME:\n"
            "• Prüfen Sie, ob ein ECU-Firmware-Update verfügbar ist\n"
            "• Beim Händler die Steuergeräte-Software aktualisieren lassen\n"
            "• Falls wiederholt: Steuergerät muss möglicherweise ersetzt werden"
        ),
    },

    # ══════════════════════════════════════════════
    # GENERAL / CONVERSATIONAL (49-50)
    # ══════════════════════════════════════════════

    {
        "id": 49,
        "category": "general",
        "input": "What is OBD-II?",
        "lang": "en",
        "output": (
            "OBD-II stands for On-Board Diagnostics, version 2. It's a standardized system "
            "in every car sold since 1996 (in the US) that monitors your vehicle's health.\n\n"
            "What it does:\n"
            "• Monitors engine, transmission, emissions, and other systems\n"
            "• Stores fault codes (DTCs) when something goes wrong\n"
            "• Turns on the check engine light when it detects a problem\n\n"
            "The OBD-II port is usually under the dashboard near the steering column. "
            "You can plug in a scan tool ($20–$50 on Amazon) to read the codes yourself, "
            "or get a free scan at most auto parts stores.\n\n"
            "Common code categories:\n"
            "• P = Powertrain (engine/transmission)\n"
            "• B = Body\n"
            "• C = Chassis (brakes/suspension)\n"
            "• U = Network (communication)"
        ),
    },
    {
        "id": 50,
        "category": "general",
        "input": "Difference between synthetic and conventional oil?",
        "lang": "en",
        "output": (
            "The main differences:\n\n"
            "Conventional oil:\n"
            "• Made from refined crude oil\n"
            "• Cheaper ($25–$50 per oil change)\n"
            "• Change every 5,000 km\n"
            "• Fine for older, simpler engines\n\n"
            "Synthetic oil:\n"
            "• Chemically engineered for better performance\n"
            "• Costs more ($50–$120 per oil change)\n"
            "• Lasts 10,000–15,000 km between changes\n"
            "• Better protection at extreme temperatures\n"
            "• Better for turbo engines and modern cars\n"
            "• Flows better in cold weather (easier starts)\n\n"
            "Bottom line: Synthetic costs more per change but you change it less often. "
            "Over a year, the total cost is similar. Most modern cars require synthetic — "
            "check your owner's manual."
        ),
    },

    # ══════════════════════════════════════════════
    # AUTOMOTIVE ENGINEERING / AUTOSAR / PROTOCOLS (51-60)
    # ══════════════════════════════════════════════

    {
        "id": 51,
        "category": "engineering",
        "input": "What is ARXML?",
        "lang": "en",
        "output": (
            "ARXML (AUTOSAR XML) is the standard file format used by AUTOSAR "
            "(AUTomotive Open System ARchitecture) to describe the software architecture "
            "of automotive ECUs.\n\n"
            "Key points:\n"
            "• ARXML files use XML format and follow the AUTOSAR schema\n"
            "• They describe software components (SWCs), interfaces, ports, data types, "
            "communication signals, and system topology\n"
            "• The file extension is .arxml\n"
            "• Used by tools like Vector DaVinci, ETAS ISOLAR, EB tresos, and Artop\n\n"
            "Common contents of ARXML files:\n"
            "• Software Component Descriptions (SWC-D)\n"
            "• ECU Extract of System Description\n"
            "• BSW Module Configuration\n"
            "• Communication matrices (signals, PDUs, I-PDU groups)\n"
            "• Data type definitions (Application & Implementation types)\n\n"
            "ARXML is essential in modern automotive development — it enables standardized "
            "exchange of ECU software architecture between OEMs, Tier-1 suppliers, and tool vendors."
        ),
    },
    {
        "id": 52,
        "category": "engineering",
        "input": "What is AUTOSAR?",
        "lang": "en",
        "output": (
            "AUTOSAR (AUTomotive Open System ARchitecture) is a worldwide development "
            "partnership of automotive OEMs, suppliers, and tool vendors. It defines a "
            "standardized software architecture for automotive ECUs.\n\n"
            "Two platforms:\n"
            "• AUTOSAR Classic Platform — for deeply embedded, real-time ECUs (engine control, "
            "braking, transmission). Based on OSEK/VDX RTOS, static configuration.\n"
            "• AUTOSAR Adaptive Platform — for high-performance ECUs (ADAS, infotainment, "
            "autonomous driving). Based on POSIX (Linux), dynamic configuration, uses "
            "SOA (Service-Oriented Architecture) with ara::com.\n\n"
            "Key layers in Classic AUTOSAR:\n"
            "• Application Layer — SWCs (Software Components)\n"
            "• RTE (Runtime Environment) — middleware connecting SWCs to BSW\n"
            "• BSW (Basic Software) — OS, COM, diagnostics (DEM/DCM/FIM), memory (NvM), "
            "MCAL (Microcontroller Abstraction Layer)\n\n"
            "AUTOSAR enables ECU software reuse across different vehicles and suppliers, "
            "reducing development cost and time-to-market."
        ),
    },
    {
        "id": 53,
        "category": "engineering",
        "input": "What is CAN bus?",
        "lang": "en",
        "output": (
            "CAN (Controller Area Network) is the most widely used communication protocol "
            "in vehicles. Developed by Bosch in 1986, it allows ECUs to communicate without "
            "a central host computer.\n\n"
            "Key features:\n"
            "• Multi-master, message-based protocol (no node addressing)\n"
            "• Differential two-wire bus (CAN_H and CAN_L) — noise resistant\n"
            "• Speeds: Classical CAN up to 1 Mbit/s, CAN FD up to 8 Mbit/s\n"
            "• Message priority based on ID (lower ID = higher priority)\n"
            "• Built-in error detection: CRC, bit stuffing, frame check\n\n"
            "Common vehicle CAN networks:\n"
            "• Powertrain CAN (500 kbit/s) — engine, transmission\n"
            "• Chassis CAN (500 kbit/s) — ABS, ESP, steering\n"
            "• Body CAN (125–250 kbit/s) — lights, windows, doors\n"
            "• Infotainment CAN / CAN FD — multimedia, connectivity\n\n"
            "Related file: DBC files (.dbc) define CAN message/signal layouts.\n"
            "Tools: Vector CANoe, CANalyzer, PCAN, BusMaster."
        ),
    },
    {
        "id": 54,
        "category": "engineering",
        "input": "What is UDS protocol?",
        "lang": "en",
        "output": (
            "UDS (Unified Diagnostic Services) is the standard protocol for ECU diagnostics "
            "in modern vehicles, defined by ISO 14229.\n\n"
            "Key UDS services:\n"
            "• 0x10 DiagnosticSessionControl — switch between sessions\n"
            "• 0x11 ECUReset — reset the ECU\n"
            "• 0x14 ClearDiagnosticInformation — clear DTCs\n"
            "• 0x19 ReadDTCInformation — read stored fault codes\n"
            "• 0x22 ReadDataByIdentifier — read data (e.g., VIN, sensor values)\n"
            "• 0x27 SecurityAccess — seed-key authentication\n"
            "• 0x2E WriteDataByIdentifier — write calibration data\n"
            "• 0x31 RoutineControl — run ECU routines\n"
            "• 0x34/0x36/0x37 — firmware download (RequestDownload, TransferData, TransferExit)\n"
            "• 0x3E TesterPresent — keep session alive\n\n"
            "Transport layers:\n"
            "• DoIP (Diagnostics over IP) — ISO 13400, over Ethernet\n"
            "• ISO-TP (ISO 15765) — over CAN bus\n\n"
            "UDS is used by OEM diagnostic testers, production line end-of-line tools, "
            "and aftermarket scan tools."
        ),
    },
    {
        "id": 55,
        "category": "engineering",
        "input": "What is a DBC file?",
        "lang": "en",
        "output": (
            "A DBC file (.dbc) is a CAN database file that describes the messages and "
            "signals on a CAN bus network.\n\n"
            "Contents of a DBC file:\n"
            "• Message definitions — ID, name, length (DLC), transmitting node\n"
            "• Signal definitions — name, start bit, length, byte order (Intel/Motorola), "
            "scaling factor, offset, min/max, unit\n"
            "• Node definitions — ECU names on the network\n"
            "• Value descriptions — mapping numeric values to text labels\n"
            "• Comments and attribute definitions\n\n"
            "Example:\n"
            "  BO_ 0x123 EngineData: 8 ECM\n"
            "   SG_ EngineRPM : 0|16@1+ (0.25,0) [0|16000] \"rpm\" Vector__XXX\n"
            "   SG_ CoolantTemp : 16|8@1+ (1,-40) [-40|215] \"degC\" Vector__XXX\n\n"
            "Created by: Vector CANdb++ Editor\n"
            "Used by: CANoe, CANalyzer, Vehicle Spy, Python cantools library.\n"
            "DBC is a de facto industry standard format for CAN network descriptions."
        ),
    },
    {
        "id": 56,
        "category": "engineering",
        "input": "What is DLT in automotive?",
        "lang": "en",
        "output": (
            "DLT (Diagnostic Log and Trace) is a standardized logging protocol defined by "
            "AUTOSAR for collecting log and trace messages from automotive ECUs.\n\n"
            "Key features:\n"
            "• Standardized by AUTOSAR and GENIVI (now COVESA)\n"
            "• Structured log format: timestamp, ECU ID, App ID, Context ID, log level, payload\n"
            "• Supports log levels: FATAL, ERROR, WARN, INFO, DEBUG, VERBOSE\n"
            "• Network-based — logs can be collected remotely over IP\n"
            "• Supports both verbose and non-verbose (binary) modes\n\n"
            "Components:\n"
            "• DLT Daemon — central log collector running on the ECU (usually Linux-based)\n"
            "• DLT Library — API for applications to send log messages\n"
            "• DLT Viewer — Desktop tool to view and filter logs (Qt-based)\n"
            "• DLT Client — connects to daemon for live log streaming\n\n"
            "Commonly used in:\n"
            "• AUTOSAR Adaptive Platform ECUs\n"
            "• Infotainment systems (Android Automotive, Linux-based)\n"
            "• ADAS and autonomous driving platforms\n\n"
            "Repository: github.com/COVESA/dlt-daemon"
        ),
    },
    {
        "id": 57,
        "category": "engineering",
        "input": "What is SOME/IP?",
        "lang": "en",
        "output": (
            "SOME/IP (Scalable service-Oriented MiddlewarE over IP) is a communication "
            "protocol for automotive Ethernet, specified by AUTOSAR.\n\n"
            "Key features:\n"
            "• Service-oriented architecture (SOA) — services, methods, events, fields\n"
            "• Runs over TCP/UDP on automotive Ethernet\n"
            "• Service Discovery (SOME/IP-SD) — dynamic service registration and discovery\n"
            "• Serialization — structured data encoding for messages\n"
            "• Supports request/response, fire-and-forget, publish/subscribe patterns\n\n"
            "Use cases:\n"
            "• ADAS sensor data distribution (camera, radar, lidar)\n"
            "• Vehicle diagnostics over IP (DoIP + SOME/IP)\n"
            "• Infotainment and connectivity services\n"
            "• Software update coordination (OTA)\n\n"
            "Part of the AUTOSAR Adaptive Platform (ara::com binding).\n"
            "Implementations: vsomeip (open source by COVESA/BMW), Vector SOMEIPLib."
        ),
    },
    {
        "id": 58,
        "category": "engineering",
        "input": "Explain ECU flashing",
        "lang": "en",
        "output": (
            "ECU flashing (reprogramming) is the process of updating the firmware/software "
            "on an automotive ECU.\n\n"
            "Methods:\n"
            "• UDS-based flashing — uses RequestDownload (0x34), TransferData (0x36), "
            "TransferExit (0x37) over CAN (ISO-TP) or Ethernet (DoIP)\n"
            "• OTA (Over-The-Air) — remote update via cellular/Wi-Fi, used by Tesla, BMW, etc.\n"
            "• Bootloader flashing — direct flash via JTAG/SWD for development\n\n"
            "Typical flash sequence:\n"
            "1. Enter programming session (UDS 0x10 02)\n"
            "2. Security access (UDS 0x27 — seed/key)\n"
            "3. Erase flash memory (UDS 0x31 routine)\n"
            "4. Download firmware (0x34 → 0x36 blocks → 0x37)\n"
            "5. Check integrity (CRC/hash verification)\n"
            "6. ECU reset (UDS 0x11)\n\n"
            "File formats: Intel HEX (.hex), Motorola S-Record (.s19), binary (.bin)\n"
            "Tools: Vector vFlash, ETAS INCA, Lauterbach TRACE32 (debug flash).\n"
            "Safety: A failed flash can brick the ECU — always ensure stable power supply."
        ),
    },
    {
        "id": 59,
        "category": "engineering",
        "input": "What is ODX?",
        "lang": "en",
        "output": (
            "ODX (Open Diagnostic data eXchange) is a standardized XML-based format for "
            "describing vehicle diagnostic data, defined by ISO 22901.\n\n"
            "Also known as: MVCI (Modular Vehicle Communication Interface) server data.\n\n"
            "ODX file categories:\n"
            "• ODX-D (Diagnostics) — ECU diagnostic services, DTCs, routines\n"
            "• ODX-C (Communication) — protocol parameters, CAN/DoIP/K-Line settings\n"
            "• ODX-F (Flash) — ECU reprogramming data and sequences\n"
            "• ODX-V (Vehicle) — vehicle-level information\n"
            "• ODX-E (ECU Config) — ECU configuration and variants\n\n"
            "Related:\n"
            "• PDX — Packaged ODX (ZIP container with multiple ODX files)\n"
            "• Used alongside UDS (ISO 14229) for diagnostic communication\n"
            "• Tools: Vector ODXStudio, ETAS BOA, Softing DTS\n\n"
            "ODX enables diagnostic tool vendors to support multiple OEM vehicles "
            "with a single standardized data format."
        ),
    },
    {
        "id": 60,
        "category": "engineering",
        "input": "What is LIN bus?",
        "lang": "en",
        "output": (
            "LIN (Local Interconnect Network) is a low-cost serial communication protocol "
            "used in vehicles for simple, non-safety-critical functions.\n\n"
            "Key features:\n"
            "• Single-wire bus — cheaper than CAN (no differential pair)\n"
            "• Master-slave architecture (1 master, up to 16 slaves)\n"
            "• Speed: up to 20 kbit/s\n"
            "• Deterministic scheduling via a schedule table\n"
            "• Based on UART/SCI hardware — no special controller needed\n\n"
            "Typical applications:\n"
            "• Rain/light sensors\n"
            "• Seat position motors\n"
            "• Mirror adjustment\n"
            "• Window regulators\n"
            "• Climate control actuators\n"
            "• Steering wheel buttons\n\n"
            "Related: LDF files (.ldf) describe the LIN network (nodes, signals, schedule).\n"
            "LIN is usually a sub-bus connected to the main CAN network through a gateway ECU."
        ),
    },

    # ══════════════════════════════════════════════
    # UDS SERVICES — DETAILED (61-70)
    # ══════════════════════════════════════════════

    {
        "id": 61,
        "category": "engineering",
        "input": "Why is UDS SecurityAccess denied? Seed-key authentication",
        "lang": "en",
        "output": (
            "UDS SecurityAccess (Service 0x27) uses a seed-key challenge-response mechanism "
            "to protect sensitive ECU operations like flashing, writing calibration data, or "
            "clearing certain DTCs.\n\n"
            "HOW IT WORKS:\n"
            "1. Tester sends: SecurityAccess Request (0x27) with sub-function 0x01 (requestSeed)\n"
            "2. ECU responds: with a random seed (e.g., 4 bytes)\n"
            "3. Tester computes: the key using a secret algorithm (seed + secret → key)\n"
            "4. Tester sends: SecurityAccess Request (0x27) with sub-function 0x02 (sendKey) + computed key\n"
            "5. ECU verifies: if key matches → access granted; if not → NRC 0x35 (invalidKey)\n\n"
            "COMMON REASONS FOR DENIAL:\n"
            "• NRC 0x35 (invalidKey) — wrong algorithm or wrong secret constant\n"
            "• NRC 0x36 (exceededNumberOfAttempts) — too many failed tries, ECU locked. "
            "Wait for timeout (usually 10s) or power cycle\n"
            "• NRC 0x37 (requiredTimeDelayNotExpired) — must wait before retrying\n"
            "• NRC 0x22 (conditionsNotCorrect) — wrong session. Must be in "
            "Extended (0x03) or Programming (0x02) session first\n"
            "• NRC 0x24 (requestSequenceError) — sent sendKey before requestSeed\n\n"
            "FIXING IT:\n"
            "• Ensure correct diagnostic session: send 0x10 03 (ExtendedDiagnosticSession) first\n"
            "• Use the correct security level (sub-functions come in pairs: 0x01/0x02, 0x03/0x04, etc.)\n"
            "• Verify your seed-key algorithm matches the ECU's — this is OEM-specific and often "
            "protected. Check ODX/A2L files or OEM documentation\n"
            "• If locked out (NRC 0x36): power-cycle the ECU or wait for the delay timer\n"
            "• Check that TesterPresent (0x3E) is active to keep the session alive"
        ),
    },
    {
        "id": 62,
        "category": "engineering",
        "input": "UDS NRC negative response codes explained",
        "lang": "en",
        "output": (
            "UDS Negative Response Codes (NRCs) are error codes returned by an ECU when a "
            "diagnostic request fails. The response format is: 0x7F [ServiceID] [NRC]\n\n"
            "COMMON NRCs:\n"
            "• 0x10 generalReject — request rejected, no specific reason\n"
            "• 0x11 serviceNotSupported — ECU doesn't support this service\n"
            "• 0x12 subFunctionNotSupported — valid service but unknown sub-function\n"
            "• 0x13 incorrectMessageLengthOrInvalidFormat — wrong payload length\n"
            "• 0x14 responseTooLong — response exceeds transport layer capacity\n"
            "• 0x22 conditionsNotCorrect — prerequisites not met (e.g., wrong session, "
            "engine running, vehicle speed > 0)\n"
            "• 0x24 requestSequenceError — services called in wrong order\n"
            "• 0x25 noResponseFromSubnetComponent — gateway timeout from sub-ECU\n"
            "• 0x31 requestOutOfRange — DID/RID not valid or parameter out of bounds\n"
            "• 0x33 securityAccessDenied — security level not unlocked\n"
            "• 0x35 invalidKey — wrong key in SecurityAccess\n"
            "• 0x36 exceededNumberOfAttempts — too many failed security attempts\n"
            "• 0x37 requiredTimeDelayNotExpired — must wait before retry\n"
            "• 0x70 uploadDownloadNotAccepted — flash preconditions not met\n"
            "• 0x71 transferDataSuspended — flash transfer interrupted\n"
            "• 0x72 generalProgrammingFailure — flash write failed\n"
            "• 0x73 wrongBlockSequenceCounter — out-of-order flash block\n"
            "• 0x78 requestCorrectlyReceivedResponsePending — ECU is busy, wait for final response\n"
            "• 0x7E subFunctionNotSupportedInActiveSession — switch session first\n"
            "• 0x7F serviceNotSupportedInActiveSession — need ExtendedSession or Programming"
        ),
    },
    {
        "id": 63,
        "category": "engineering",
        "input": "How does UDS ReadDTC work?",
        "lang": "en",
        "output": (
            "UDS ReadDTCInformation (Service 0x19) is used to read fault codes and their "
            "status from an ECU.\n\n"
            "COMMON SUB-FUNCTIONS:\n"
            "• 0x01 reportNumberOfDTCByStatusMask — count of DTCs matching a status mask\n"
            "• 0x02 reportDTCByStatusMask — list DTCs matching a status mask\n"
            "• 0x04 reportDTCSnapshotRecordByDTCNumber — freeze frame data for a specific DTC\n"
            "• 0x06 reportDTCExtendedDataRecordByDTCNumber — extended data (occurrence counter, "
            "aging counter, timestamps)\n"
            "• 0x0A reportSupportedDTC — all DTCs the ECU can detect\n\n"
            "DTC STATUS BYTE (ISO 14229):\n"
            "• Bit 0: testFailed — DTC is currently active\n"
            "• Bit 1: testFailedThisOperationCycle\n"
            "• Bit 2: pendingDTC — failed but not yet confirmed\n"
            "• Bit 3: confirmedDTC — fault confirmed (stored)\n"
            "• Bit 4: testNotCompletedSinceLastClear\n"
            "• Bit 5: testFailedSinceLastClear\n"
            "• Bit 6: testNotCompletedThisOperationCycle\n"
            "• Bit 7: warningIndicatorRequested — MIL/warning light on\n\n"
            "EXAMPLE:\n"
            "  Request:  19 02 09 (report DTCs with status mask 0x09 = testFailed + confirmedDTC)\n"
            "  Response: 59 02 09 [DTC1_HighByte DTC1_MidByte DTC1_LowByte Status] ...\n\n"
            "Use 0x14 (ClearDiagnosticInformation) to clear DTCs after repair: 14 FF FF FF (all groups)"
        ),
    },
    {
        "id": 64,
        "category": "engineering",
        "input": "What is DoIP?",
        "lang": "en",
        "output": (
            "DoIP (Diagnostics over Internet Protocol) is a transport protocol for UDS "
            "diagnostics over automotive Ethernet, defined by ISO 13400.\n\n"
            "KEY FEATURES:\n"
            "• Runs over TCP/IP on standard Ethernet (100BASE-T1 or 1000BASE-T1)\n"
            "• Port: 13400 (TCP for diagnostics, UDP for vehicle discovery)\n"
            "• Supports vehicle identification (VIN) and ECU discovery\n"
            "• Enables remote diagnostics (over Wi-Fi, cellular)\n"
            "• Much faster than CAN-based diagnostics (ISO-TP)\n\n"
            "DoIP ARCHITECTURE:\n"
            "• DoIP Entity (ECU side) — gateway that bridges Ethernet to internal CAN/LIN\n"
            "• DoIP Tester (tool side) — diagnostic tester software\n"
            "• Vehicle Discovery: tester sends UDP broadcast → DoIP entities respond with VIN\n"
            "• Routing Activation: tester establishes TCP connection → authenticates\n"
            "• Diagnostic Messages: UDS requests/responses wrapped in DoIP headers\n\n"
            "DoIP HEADER:\n"
            "• Protocol version (2 bytes) + inverse\n"
            "• Payload type (2 bytes): 0x0001=Vehicle ID, 0x0005=Routing Activation, "
            "0x8001=Diagnostic Message\n"
            "• Payload length (4 bytes)\n\n"
            "Used by: BMW, Mercedes, VW Group, and most new vehicles with Ethernet.\n"
            "Tools: Vector CANoe, ETAS INCA, Wireshark (with DoIP dissector)"
        ),
    },
    {
        "id": 65,
        "category": "engineering",
        "input": "What is ISO-TP?",
        "lang": "en",
        "output": (
            "ISO-TP (ISO 15765-2) is a transport protocol that enables sending messages "
            "larger than 8 bytes (CAN limit) over CAN bus. It's essential for UDS diagnostics.\n\n"
            "FRAME TYPES:\n"
            "• Single Frame (SF) — messages up to 7 bytes (or 63 bytes for CAN FD)\n"
            "  Format: [0x0N][data] where N = length\n"
            "• First Frame (FF) — start of a multi-frame message\n"
            "  Format: [0x1N NN][data] where NNN = total length\n"
            "• Consecutive Frame (CF) — subsequent parts\n"
            "  Format: [0x2N][data] where N = sequence number (0-F, wraps)\n"
            "• Flow Control (FC) — receiver tells sender pacing parameters\n"
            "  Format: [0x30][FS][BS][STmin] where FS=flow status, BS=block size, "
            "STmin=separation time\n\n"
            "EXAMPLE (reading VIN via UDS):\n"
            "  Tester → ECU:  SF [02 22 F1 90] (ReadDataByIdentifier, DID 0xF190=VIN)\n"
            "  ECU → Tester:  FF [00 16 62 F1 90 ...] (First Frame, 22 bytes total)\n"
            "  Tester → ECU:  FC [30 00 0A] (Flow Control: continue, no block limit, 10ms)\n"
            "  ECU → Tester:  CF [21 ...] CF [22 ...] (Consecutive Frames)\n\n"
            "Padding: CAN frames are padded to 8 bytes (0x00 or 0xAA/0x55).\n"
            "Tools: Python can-isotp library, Vector CANoe"
        ),
    },
]
# ─────────────────────────────────────────────────

SUPPORTED_LANGUAGES = {
    "en": "English",
    "de": "German (Deutsch)",
    "fr": "French (Français)",
    "es": "Spanish (Español)",
    "hi": "Hindi (हिन्दी)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "bn": "Bengali (বাংলা)",
    "gu": "Gujarati (ગુજરાતી)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "ja": "Japanese (日本語)",
    "ru": "Russian (Русский)",
    "zh": "Chinese (中文)",
    "pt": "Portuguese (Português)",
    "ar": "Arabic (العربية)",
    "ko": "Korean (한국어)",
    "it": "Italian (Italiano)",
}

LANGUAGE_DETECT_HINTS = {
    "de": ["was ", "wie ", "wann ", "ist ", "der ", "die ", "das ", "ich ", "mein ",
           "kühl", "brems", "öl", "fahr", "motor", "fehler", "leuchte", "wechsel"],
    "fr": ["quel", "quand", "comment", "est-ce", "mon ", "ma ", "le ", "la ", "les "],
    "es": ["qué ", "cuál", "cuándo", "mi ", "el ", "la ", "los ", "cómo "],
    "hi": ["क्या", "कब", "कैसे", "है", "मेरा", "गाड़ी", "इंजन"],
    "ta": ["என்ன", "எப்போது", "எப்படி", "உள்ள", "இருக்கிறது"],
    "ja": ["は", "が", "です", "ます", "の", "を", "に", "ください"],
    "ru": ["что", "как", "когда", "мой", "это", "ли", "показывает"],
    "zh": ["什么", "怎么", "是", "的", "吗", "了"],
    "ko": ["무엇", "어떻게", "입니다", "은", "는", "이"],
    "it": ["che ", "come ", "quando ", "il ", "la ", "mio "],
    "pt": ["o que", "como", "quando", "meu ", "qual"],
    "ar": ["ما", "كيف", "متى", "هل"],
}


def detect_language(text: str) -> str:
    """Simple language detection based on character/word hints"""
    text_lower = text.lower()

    # Score each language
    best_lang = "en"
    best_score = 0
    for lang, hints in LANGUAGE_DETECT_HINTS.items():
        matches = sum(1 for h in hints if h in text_lower)
        # Lower threshold for languages with distinctive characters in words
        threshold = 1 if lang in ("de", "ta") else 2
        if matches >= threshold and matches > best_score:
            best_score = matches
            best_lang = lang

    if best_score > 0:
        return best_lang

    # Check for non-Latin scripts
    for char in text:
        cp = ord(char)
        if 0x0900 <= cp <= 0x097F:
            return "hi"
        if 0x0B80 <= cp <= 0x0BFF:
            return "ta"
        if 0x0C80 <= cp <= 0x0CFF:
            return "kn"
        if 0x0C00 <= cp <= 0x0C7F:
            return "te"
        if 0x0D00 <= cp <= 0x0D7F:
            return "ml"
        if 0x0A80 <= cp <= 0x0AFF:
            return "gu"
        if 0x0A00 <= cp <= 0x0A7F:
            return "pa"
        if 0x0980 <= cp <= 0x09FF:
            return "bn"
        if 0x3040 <= cp <= 0x30FF or 0x4E00 <= cp <= 0x9FFF:
            if any(0x3040 <= ord(c) <= 0x30FF for c in text):
                return "ja"
            return "zh"
        if 0xAC00 <= cp <= 0xD7AF:
            return "ko"
        if 0x0400 <= cp <= 0x04FF:
            return "ru"
        if 0x0600 <= cp <= 0x06FF:
            return "ar"

    return "en"


# ─────────────────────────────────────────────────
# CROSS-LINGUAL TOPIC KEYWORDS
# Maps canonical topics → keywords in many languages
# Used to match any-language query to the right use case
# ─────────────────────────────────────────────────

MULTILINGUAL_KEYWORDS = {
    "engine_temperature": {
        "en": ["engine temperature", "coolant temp", "engine temp", "how hot is the engine", "running hot"],
        "de": ["kühlmitteltemperatur", "motortemperatur", "motor heiß"],
        "fr": ["température", "liquide de refroidissement", "refroidissement"],
        "es": ["temperatura del motor", "temperatura motor", "refrigerante"],
        "hi": ["इंजन तापमान", "तापमान", "कूलेंट", "इंजन गरम"],
        "ta": ["இயந்திர வெப்பநிலை", "வெப்பநிலை", "குளிரூட்டி", "எஞ்சின் வெப்பம்"],
        "ja": ["エンジン温度", "冷却水温度", "水温"],
        "ru": ["температура двигателя", "температура охлаждающей", "антифриз"],
        "zh": ["发动机温度", "冷却液温度", "水温"],
        "ko": ["엔진 온도", "냉각수 온도"],
        "bn": ["ইঞ্জিন তাপমাত্রা", "তাপমাত্রা"],
        "te": ["ఇంజిన్ ఉష్ణోగ్రత", "ఉష్ణోగ్రత"],
        "kn": ["ಎಂಜಿನ್ ತಾಪಮಾನ", "ತಾಪಮಾನ"],
        "gu": ["એન્જિન તાપમાન", "તાપમાન"],
        "ml": ["എഞ്ചിൻ താപനില", "താപനില"],
        "pa": ["ਇੰਜਣ ਤਾਪਮਾਨ", "ਤਾਪਮਾਨ"],
    },
    "oil_pressure": {
        "en": ["oil pressure", "engine oil pressure"],
        "de": ["öldruck", "motoröldruck"],
        "fr": ["pression d'huile", "pression huile"],
        "es": ["presión de aceite", "presión aceite"],
        "hi": ["तेल का दबाव", "ऑयल प्रेशर", "तेल दबाव"],
        "ta": ["எண்ணெய் அழுத்தம்", "ஆயில் பிரஷர்"],
        "ja": ["オイル圧力", "油圧", "エンジンオイル", "オイル圧"],
        "ru": ["давление масла"],
        "zh": ["油压", "机油压力"],
        "ko": ["오일 압력", "유압"],
        "bn": ["তেলের চাপ"],
        "te": ["ఆయిల్ ప్రెషర్", "చమురు ఒత్తిడి"],
        "kn": ["ಎಣ್ಣೆ ಒತ್ತಡ"],
        "gu": ["ઓઇલ પ્રેશર", "તેલનું દબાણ"],
        "ml": ["ഓയിൽ പ്രഷർ", "എണ്ണ മർദ്ദം"],
        "pa": ["ਤੇਲ ਦਾ ਦਬਾਅ"],
    },
    "coolant_overheat": {
        "en": ["coolant 112", "overheating", "overheat", "too hot", "112 degrees", "engine overheat"],
        "de": ["überhitzung", "motor überhitzt", "zu heiß"],
        "fr": ["surchauffe", "trop chaud"],
        "es": ["sobrecalentamiento", "demasiado caliente"],
        "hi": ["ओवरहीटिंग", "बहुत गरम", "112 डिग्री"],
        "ta": ["அதிக வெப்பம்", "ஓவர்ஹீட்"],
        "ja": ["オーバーヒート", "過熱"],
        "ru": ["перегрев"],
    },
    "battery_voltage": {
        "en": ["battery voltage", "battery low", "11.6v", "alternator"],
        "de": ["batteriespannung", "batterie schwach"],
        "fr": ["tension batterie", "batterie faible"],
        "es": ["voltaje batería", "batería baja"],
        "hi": ["बैटरी वोल्टेज", "बैटरी कम"],
        "ta": ["பேட்டரி வோல்டேஜ்", "மின்கலம்"],
        "ja": ["バッテリー電圧", "バッテリー"],
        "ru": ["напряжение аккумулятора", "аккумулятор"],
    },
    "rpm_idle": {
        "en": ["rpm", "idle rpm", "idling", "idle speed", "high idle"],
        "de": ["leerlaufdrehzahl", "drehzahl"],
        "fr": ["régime ralenti", "tours par minute"],
        "es": ["rpm en ralentí", "ralentí"],
        "hi": ["आरपीएम", "आइडलिंग"],
        "ta": ["ஆர்பிஎம்", "சுழற்சி"],
        "ja": ["回転数", "アイドリング"],
    },
    "oil_change": {
        "en": ["oil change", "change oil", "engine oil", "when oil change", "oil interval"],
        "de": ["ölwechsel", "öl wechseln"],
        "fr": ["vidange", "changer huile"],
        "es": ["cambio de aceite", "cambiar aceite"],
        "hi": ["ऑयल बदलना", "तेल बदलना", "ऑयल चेंज"],
        "ta": ["எண்ணெய் மாற்றம்", "ஆயில் மாற்ற"],
        "ja": ["オイル交換"],
        "ru": ["замена масла"],
    },
    "brake_pads": {
        "en": ["brake pad", "brake pads", "brakes", "brake replacement", "brake change"],
        "de": ["bremsbeläge", "bremsen", "bremsbelag"],
        "fr": ["plaquettes de frein", "plaquettes", "frein"],
        "es": ["pastillas de freno", "frenos"],
        "hi": ["ब्रेक पैड", "ब्रेक बदलना"],
        "ta": ["பிரேக் பேட்", "பிரேக்"],
        "ja": ["ブレーキパッド", "ブレーキ"],
    },
    "tire_rotation": {
        "en": ["tire rotation", "rotate tires", "tire wear", "tire"],
        "de": ["reifenwechsel", "reifen"],
        "fr": ["rotation pneus", "pneus"],
        "es": ["rotación neumáticos", "neumáticos", "llantas"],
        "hi": ["टायर रोटेशन", "टायर"],
        "ta": ["டயர் ரொட்டேஷன்", "டயர்"],
    },
    "air_filter": {
        "en": ["air filter", "engine air filter", "replace air filter"],
        "de": ["luftfilter"],
        "fr": ["filtre à air"],
        "es": ["filtro de aire"],
        "hi": ["एयर फिल्टर"],
        "ta": ["காற்று வடிகட்டி", "ஏர் பில்டர்"],
    },
    "timing_belt": {
        "en": ["timing belt", "timing chain", "cambelt"],
        "de": ["zahnriemen"],
        "fr": ["courroie de distribution"],
        "es": ["correa de distribución"],
        "hi": ["टाइमिंग बेल्ट"],
        "ta": ["டைமிங் பெல்ட்"],
    },
    "brake_fluid": {
        "en": ["brake fluid", "bleeding brakes"],
        "de": ["bremsflüssigkeit"],
        "fr": ["liquide de frein"],
        "es": ["líquido de frenos"],
        "hi": ["ब्रेक फ्लुइड"],
        "ta": ["பிரேக் ஃப்ளூயிட்"],
    },
    "coolant_flush": {
        "en": ["coolant flush", "flush coolant", "radiator flush", "coolant change"],
        "de": ["kühlmittel", "kühlmittel wechseln"],
        "fr": ["vidange liquide refroidissement"],
        "es": ["cambio refrigerante", "liquido refrigerante"],
        "hi": ["कूलेंट फ्लश", "कूलेंट बदलना"],
        "ta": ["குளிரூட்டி மாற்றம்"],
    },
    "transmission_fluid": {
        "en": ["transmission fluid", "gearbox oil", "transmission oil"],
        "de": ["getriebeöl"],
        "fr": ["huile de transmission", "huile boîte"],
        "es": ["aceite transmisión", "líquido transmisión"],
        "hi": ["ट्रांसमिशन फ्लुइड", "गियरबॉक्स"],
        "ta": ["டிரான்ஸ்மிஷன் ஃப்ளூயிட்", "கியர்பாக்ஸ்"],
    },
    "grinding_brakes": {
        "en": ["grinding", "grinding noise", "metal grinding", "brake grinding"],
        "de": ["schleifen", "schleifgeräusch"],
        "fr": ["grincement", "frein grince"],
        "es": ["chirrido frenos", "ruido al frenar"],
        "hi": ["ब्रेक से आवाज", "घिसने की आवाज"],
        "ta": ["பிரேக் சத்தம்", "உரசும் சத்தம்"],
    },
    "engine_shaking": {
        "en": ["engine shaking", "shaking idle", "vibrating engine", "rough idle"],
        "de": ["motor rüttelt", "motor vibriert"],
        "fr": ["moteur vibre", "tremble au ralenti"],
        "es": ["motor tiembla", "vibración motor"],
        "hi": ["इंजन कांप रहा", "इंजन हिल रहा"],
        "ta": ["இயந்திரம் நடுங்குகிறது", "எஞ்சின் ஆடுகிறது"],
    },
    "car_wont_start": {
        "en": ["won't start", "wont start", "just clicks", "no start", "car dead"],
        "de": ["springt nicht an", "startet nicht"],
        "fr": ["ne démarre pas"],
        "es": ["no arranca", "no enciende"],
        "hi": ["गाड़ी स्टार्ट नहीं हो रही", "स्टार्ट नहीं"],
        "ta": ["காரை ஸ்டார்ட் ஆகவில்லை", "ஸ்டார்ட் ஆகல"],
    },
    "car_overheating_traffic": {
        "en": ["overheating in traffic", "overheat traffic", "hot in traffic"],
        "de": ["überhitzung im stau"],
        "fr": ["surchauffe embouteillage"],
        "es": ["sobrecalentamiento tráfico"],
        "hi": ["ट्रैफिक में ओवरहीट"],
        "ta": ["ட்ராபிக்கில் ஓவர்ஹீட்"],
    },
    "steering_shake": {
        "en": ["steering wheel shakes", "steering vibration", "shake highway"],
        "de": ["lenkrad wackelt", "vibriert bei geschwindigkeit"],
        "fr": ["volant vibre", "vibration au volant"],
        "es": ["volante tiembla", "vibración volante"],
        "hi": ["स्टीयरिंग कांप रहा"],
        "ta": ["ஸ்டீயரிங் நடுங்குகிறது"],
    },
    "check_engine_safe": {
        "en": ["check engine light", "engine light", "safe to drive check engine", "cel"],
        "de": ["motorkontrollleuchte"],
        "fr": ["voyant moteur"],
        "es": ["luz check engine", "luz motor"],
        "hi": ["चेक इंजन लाइट"],
        "ta": ["செக் எஞ்சின் லைட்"],
    },
    "abs_warning": {
        "en": ["abs warning", "abs light", "abs lamp"],
        "de": ["abs-warnleuchte", "abs leuchte"],
        "fr": ["voyant abs"],
        "es": ["luz abs"],
        "hi": ["एबीएस लाइट"],
        "ta": ["ஏபிஎஸ் எச்சரிக்கை"],
    },
    "oil_pressure_warning": {
        "en": ["oil pressure light", "oil light", "oil warning", "oil lamp"],
        "de": ["öldruckwarnung", "öl leuchte"],
        "fr": ["voyant huile", "pression huile"],
        "es": ["luz aceite"],
        "hi": ["ऑयल प्रेशर लाइट"],
        "ta": ["ஆயில் எச்சரிக்கை"],
    },
    "oil_leak": {
        "en": ["oil leak", "leaking oil"],
        "de": ["ölleck", "öl leckt"],
        "fr": ["fuite huile"],
        "es": ["fuga aceite"],
        "hi": ["तेल लीक", "ऑयल लीक"],
        "ta": ["ஆயில் லீக்", "எண்ணெய் கசிவு"],
    },
    "catalytic_converter_cost": {
        "en": ["catalytic converter", "cat converter", "catalytic cost"],
        "de": ["katalysator"],
        "fr": ["catalyseur", "pot catalytique"],
        "es": ["convertidor catalítico", "catalizador"],
        "hi": ["कैटेलिटिक कनवर्टर"],
        "ta": ["கேடலிடிக் கன்வெர்ட்டர்"],
    },
    "brake_pad_cost": {
        "en": ["brake pad cost", "brake replacement cost", "brake price"],
        "de": ["bremsbelag kosten"],
        "fr": ["coût plaquettes"],
        "es": ["costo pastillas freno"],
        "hi": ["ब्रेक पैड का खर्चा"],
        "ta": ["பிரேக் பேட் செலவு"],
    },
    "smoking_engine": {
        "en": ["smoking engine", "engine smoke", "car smoking", "smoke from engine", "bonnet smoke"],
        "de": ["motor raucht"],
        "fr": ["moteur fume"],
        "es": ["motor echa humo"],
        "hi": ["इंजन से धुआं", "धुआं आ रहा"],
        "ta": ["எஞ்சினில் புகை", "புகை வருகிறது"],
    },
    "brakes_not_working": {
        "en": ["brakes not working", "brake failure", "no brakes", "brakes failed"],
        "de": ["bremsen funktionieren nicht"],
        "fr": ["freins ne fonctionnent pas"],
        "es": ["frenos no funcionan"],
        "hi": ["ब्रेक काम नहीं कर रहे"],
        "ta": ["பிரேக் வேலை செய்யவில்லை"],
    },
    "obdii": {
        "en": ["obd-ii", "obd2", "obdii", "on-board diagnostics", "what is obd"],
        "de": ["was ist obd"],
        "fr": ["qu'est-ce que obd"],
        "es": ["qué es obd"],
        "hi": ["ओबीडी क्या है"],
        "ta": ["ஓபிடி என்றால் என்ன"],
    },
    "synthetic_oil": {
        "en": ["synthetic oil", "conventional oil", "synthetic vs conventional"],
        "de": ["synthetisches öl", "konventionelles öl"],
        "fr": ["huile synthétique"],
        "es": ["aceite sintético"],
        "hi": ["सिंथेटिक ऑयल"],
        "ta": ["செயற்கை எண்ணெய்"],
    },
    "dlt_log": {
        "en": ["dlt log", "ecu log", "dlt error", "dlt fatal", "dlt levels"],
        "de": ["dlt fehler", "ecu log", "steuergerät log"],
        "fr": ["journal dlt", "log ecu"],
        "es": ["registro dlt", "log ecu"],
        "hi": ["डीएलटी लॉग"],
        "ta": ["டிஎல்டி லாக்"],
    },
    "burning_rubber": {
        "en": ["burning rubber", "rubber smell", "burnt rubber"],
        "de": ["verbranntem gummi", "gummigeruch"],
        "hi": ["जलते रबर की गंध"],
        "ta": ["ரப்பர் எரியும் வாசனை"],
    },
    "pulling_braking": {
        "en": ["pulling left", "pulling right", "pulls when braking", "car pulls"],
        "fr": ["tire à gauche", "tire à droite"],
        "hi": ["बाईं तरफ खिंचना"],
        "ta": ["இடது பக்கம் இழுக்கிறது"],
    },
    # DTC codes — match any language asking about them
    "dtc_p0301": {
        "en": ["p0301", "misfire cylinder 1"],
        "hi": ["पी0301"],
        "ta": ["பி0301"],
    },
    "dtc_p0420": {
        "en": ["p0420", "catalyst efficiency"],
        "de": ["p0420", "katalysator"],
    },
    "dtc_c0035": {
        "en": ["c0035", "wheel speed sensor"],
    },
    "dtc_p0171": {
        "en": ["p0171", "system too lean"],
        "es": ["p0171"],
    },
    "dtc_p0300_p0171": {
        "en": ["p0300 p0171", "p0171 p0300", "multiple misfire lean"],
    },
    "dtc_u0100": {
        "en": ["u0100", "lost communication ecm"],
    },
    "dtc_p0442": {
        "en": ["p0442", "evap leak"],
        "fr": ["p0442"],
    },
    "dtc_b0001": {
        "en": ["b0001", "airbag"],
        "hi": ["बी0001", "एयरबैग"],
    },
    "dtc_p0700_p0741": {
        "en": ["p0700", "p0741", "torque converter"],
        "ja": ["p0700", "p0741", "トルクコンバーター"],
    },
    "dtc_p0562": {
        "en": ["p0562", "low voltage"],
        "ru": ["p0562"],
    },
    "heap_overflow_ecu": {
        "en": ["heap overflow", "ecu memory"],
        "de": ["heap overflow", "speicher"],
    },
    "arxml": {
        "en": ["arxml", "autosar xml", ".arxml"],
    },
    "autosar": {
        "en": ["autosar", "autosar classic", "autosar adaptive", "autosar platform"],
        "de": ["autosar"],
        "ja": ["オートザー"],
    },
    "can_bus": {
        "en": ["can bus", "canbus", "controller area network", "can protocol", "can fd"],
        "de": ["can-bus"],
        "ja": ["canバス"],
    },
    "uds_protocol": {
        "en": ["uds protocol", "uds diagnostic", "unified diagnostic services", "iso 14229"],
    },
    "dbc_file": {
        "en": ["dbc file", ".dbc", "can database", "dbc format"],
    },
    "dlt_protocol": {
        "en": ["dlt protocol", "dlt in automotive", "diagnostic log and trace", "dlt daemon", "dlt viewer", "what is dlt"],
    },
    "someip": {
        "en": ["some/ip", "someip", "some ip", "scalable service-oriented middleware"],
    },
    "ecu_flashing": {
        "en": ["ecu flashing", "ecu reprogramming", "ecu flash", "firmware update ecu", "ota update ecu"],
    },
    "odx": {
        "en": ["odx file", "odx format", "open diagnostic data exchange", "pdx file"],
    },
    "lin_bus": {
        "en": ["lin bus", "lin protocol", "lin network", "local interconnect network", ".ldf", "ldf file"],
    },
}

# Map each topic → use case ID(s) it matches
TOPIC_TO_USECASE_IDS = {
    "engine_temperature":      [1, 2, 3, 4, 5],
    "oil_pressure":            [6, 10],
    "coolant_overheat":        [7],
    "battery_voltage":         [8],
    "rpm_idle":                [9],
    "dtc_p0301":               [11],
    "dtc_p0420":               [12],
    "dtc_c0035":               [13],
    "dtc_p0171":               [14],
    "dtc_p0300_p0171":         [15],
    "dtc_u0100":               [16],
    "dtc_p0442":               [17],
    "dtc_b0001":               [18],
    "dtc_p0700_p0741":         [19],
    "dtc_p0562":               [20],
    "oil_change":              [21],
    "brake_pads":              [22],
    "tire_rotation":           [23],
    "air_filter":              [24],
    "timing_belt":             [25],
    "brake_fluid":             [26],
    "coolant_flush":           [27],
    "transmission_fluid":      [28],
    "grinding_brakes":         [29],
    "engine_shaking":          [30],
    "pulling_braking":         [31],
    "car_wont_start":          [32],
    "burning_rubber":          [33],
    "car_overheating_traffic": [34],
    "steering_shake":          [35],
    "check_engine_safe":       [37],
    "abs_warning":             [38],
    "oil_pressure_warning":    [39],
    "oil_leak":                [40],
    "catalytic_converter_cost":[41],
    "brake_pad_cost":          [43],
    "smoking_engine":          [44],
    "brakes_not_working":      [45],
    "dlt_log":                 [46, 47],
    "heap_overflow_ecu":       [48],
    "obdii":                   [49],
    "synthetic_oil":           [50],
    "arxml":                   [51],
    "autosar":                 [52],
    "can_bus":                 [53],
    "uds_protocol":            [54],
    "dbc_file":                [55],
    "dlt_protocol":            [56],
    "someip":                  [57],
    "ecu_flashing":            [58],
    "odx":                     [59],
    "lin_bus":                 [60],
}

# Build fast lookup: usecase id → usecase dict
_USECASE_BY_ID = {uc["id"]: uc for uc in AUTOMOTIVE_USECASES}


def find_usecase_by_topic(user_input: str):
    """Cross-lingual topic matching.
    Returns (usecase_dict, detected_lang) or (None, detected_lang).
    Works for ANY language — matches Tamil, Hindi, etc. to English use cases.
    """
    text_lower = user_input.lower().strip()
    detected_lang = detect_language(user_input)

    best_topic = None
    best_score = 0

    for topic, lang_keywords in MULTILINGUAL_KEYWORDS.items():
        for lang, keywords in lang_keywords.items():
            for kw in keywords:
                if kw.lower() in text_lower:
                    # Longer keyword matches are more specific → better score
                    score = len(kw)
                    if score > best_score:
                        best_score = score
                        best_topic = topic

    if best_topic and best_topic in TOPIC_TO_USECASE_IDS:
        uc_ids = TOPIC_TO_USECASE_IDS[best_topic]
        # Try to find a use case in the user's language
        for uid in uc_ids:
            uc = _USECASE_BY_ID.get(uid)
            if uc and uc.get("lang") == detected_lang:
                return uc, detected_lang
        # Fallback to the first (usually English) use case
        uc = _USECASE_BY_ID.get(uc_ids[0])
        if uc:
            return uc, detected_lang

    return None, detected_lang
