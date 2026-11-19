# Error examples (validation, XGLM majority of 3 seeds)

Each line: the prefix the model saw ‖ the next words it had not seen. p = switch probability.

## duration: 1-2 called 3-6

- **Cantonese-English**: 你有冇聽講Samsung 最新的Galaxy A56同 ‖ A36已  
  true switch 1, true duration 1-2; p XGLM 0.727, p lexical 0.072; name-like
- **Cantonese-English**: 1月24日公開售票，你可以try your luck ‖ 嗰日  
  true switch 1, true duration 1-2; p XGLM 0.482, p lexical 0.064
- **Philippines-English**: Pagdating sa international issues, I believe ‖ na we should  
  true switch 1, true duration 1-2; p XGLM 0.46, p lexical 0.043
- **Philippines-English**: Ang pinsala sa mga power distribution infrastructure ‖ ng electric cooperatives  
  true switch 1, true duration 1-2; p XGLM 0.911, p lexical 0.106
- **Hindi-English (romanized)**: Preventive measures follow ‖ karne se, many  
  true switch 1, true duration 1-2; p XGLM 0.495, p lexical 0.218
- **Hindi-English (romanized)**: Agle saal Mahindra apni naye electric SUVs launch ‖ karega, cool move  
  true switch 1, true duration 1-2; p XGLM 0.935, p lexical 0.316
- **Spanish-English**: Las decisiones financieras deben ser tomadas con mucha responsabilidad, ya que un error puede costar mucho, ‖ trust me  
  true switch 1, true duration 1-2; p XGLM 0.914, p lexical 0.406
- **Spanish-English**: ¡No puedo esperar a ver el estreno de ' ‖ Wicked' la próxima  
  true switch 1, true duration 1-2; p XGLM 0.596, p lexical 0.467; name-like
- **Korean-English**: 그는 또한 Ursula von der Leyen의 두 번째 임기에서 key priorities ‖ 로 포함되었습니다  
  true switch 1, true duration 1-2; p XGLM 0.94, p lexical 0.064
- **Korean-English**: 요즘 엔터테인먼트 뉴스를 보면, Diddy ‖ 의 lawsuit 소식이  
  true switch 1, true duration 1-2; p XGLM 0.799, p lexical 0.177
- **Arabic-English**: تحسينات Gemini Live ‖ تبدو رائعة، right  
  true switch 1, true duration 1-2; p XGLM 0.41, p lexical 0.054
- **Arabic-English**: كنت أتابع أخبار Google أمس، وقد لاحظت أن الشركة تتخذ قرارات صعبة جدًا lately ‖ بشأن الموظفين  
  true switch 1, true duration 1-2; p XGLM 0.42, p lexical 0.084

## duration: 1-2 called 7+

- **Cantonese-English**: 如果你係一個technology enthusiast， ‖ 呢次Pixel  
  true switch 1, true duration 1-2; p XGLM 0.946, p lexical 0.704
- **Cantonese-English**: 係呀，嘅今年重點係Android 16 ‖ 同埋AI  
  true switch 1, true duration 1-2; p XGLM 0.426, p lexical 0.203
- **Philippines-English**: Nabasa niya sa balita kahapon ang tungkol sa pagbabawal sa pag-label ng ‖ imported rice, pero  
  true switch 1, true duration 1-2; p XGLM 0.396, p lexical 0.274
- **Philippines-English**: Sinabi ng mga eksperto na bihira lang ang pagkakataon na maging stable ang brine sa ibabaw ng Mars. ‖ It makes Mang  
  true switch 1, true duration 1-2; p XGLM 0.599, p lexical 0.876
- **Hindi-English (romanized)**: Jab main chhota tha, ‖ science ka subject  
  true switch 1, true duration 1-2; p XGLM 0.404, p lexical 0.721
- **Hindi-English (romanized)**: Dani Olmo ‖ aur Pau Victor  
  true switch 1, true duration 1-2; p XGLM 0.357, p lexical 0.202
- **Spanish-English**: Siempre he pensado que Lonzo tiene mucho potencial, especialmente cuando está healthy y puede contribuir en ambos lados de la cancha. Espero que esta extensión le dé más confianza para volver más fuerte, ‖ you know  
  true switch 1, true duration 1-2; p XGLM 0.806, p lexical 0.438
- **Spanish-English**: Maggie Lowenstein seguirá trabajando para que sus pacientes accedan a los medicamentos que necesitan, ‖ you know  
  true switch 1, true duration 1-2; p XGLM 0.805, p lexical 0.397
- **Korean-English**: 새로운 영화가 나왔다고 해서 친구들이랑 얘기했는데, ‖ so exciting  
  true switch 1, true duration 1-2; p XGLM 0.786, p lexical 0.455
- **Korean-English**: Fans도 frustration을 느끼고 있지만, ‖ hope를 잃지  
  true switch 1, true duration 1-2; p XGLM 0.626, p lexical 0.538
- **Arabic-English**: أظن أن الحكومة الآن تواجه صعوبات, ‖ right  
  true switch 1, true duration 1-2; p XGLM 0.942, p lexical 0.492
- **Arabic-English**: في الأخبار، الولايات المتحدة نفذت غارات جوية على الحوثيين في اليمن مستهدفة مخازن الأسلحة تحت الأرض. ‖ Wow  
  true switch 1, true duration 1-2; p XGLM 0.983, p lexical 0.848

## duration: 3-6 called 1-2

- **Cantonese-English**: 這款 SSD 型號叫做 ‖ AM9C  
  true switch 1, true duration 3-6; p XGLM 0.644, p lexical 0.025; name-like
- **Cantonese-English**: 整個事件反映咗好多現代政治嘅複雜性，唔知下次會點發展呢， ‖ fingers crossed for  
  true switch 1, true duration 3-6; p XGLM 0.929, p lexical 0.221
- **Philippines-English**: Ang galing ni Anthony Edwards sa court, talagang makikita mo ang improvement niya with every game na parang ‖ he's leveling up  
  true switch 1, true duration 3-6; p XGLM 0.568, p lexical 0.148
- **Philippines-English**: Inaabangan ko talaga ang magiging resulta ng Juice-UVS observations sa hydrogen atoms ‖ sa ibang planeta  
  true switch 1, true duration 3-6; p XGLM 0.779, p lexical 0.201
- **Hindi-English (romanized)**: Mere bhai ne mujhe bataya ki wireless power banks are super convenient. Tumhe cables ke saath struggle ‖ nahi karna padta  
  true switch 1, true duration 3-6; p XGLM 0.913, p lexical 0.441
- **Hindi-English (romanized)**: Zyada garmi ki wajah se uske chehre par wrinkles ‖ jaldi aa gaye  
  true switch 1, true duration 3-6; p XGLM 0.82, p lexical 0.517
- **Spanish-English**: A veces es difícil seguir el ritmo de los cambios tecnológicos, ‖ don't you think  
  true switch 1, true duration 3-6; p XGLM 0.882, p lexical 0.491
- **Spanish-English**: Después del partido, todos estaban muy emocionados con la victoria, ‖ especially Bennett Andersen  
  true switch 1, true duration 3-6; p XGLM 0.91, p lexical 0.511
- **Korean-English**: 이런 점에서 애플 TV가 확실히 차별화되는 것 같아요, ‖ don't you think  
  true switch 1, true duration 3-6; p XGLM 0.965, p lexical 0.588
- **Korean-English**: 그래도 주목할 만한 뉴스는 꼭 챙기려고 했어요, ‖ just in case  
  true switch 1, true duration 3-6; p XGLM 0.991, p lexical 0.549
- **Arabic-English**: المهم إنهم يتكلموا مع بعض عن ال boundaries and respect each other's needs ‖ علشان البيت يفضل  
  true switch 1, true duration 3-6; p XGLM 0.467, p lexical 0.021
- **Arabic-English**: العالم بيتغير بسرعة، ‖ especially with all  
  true switch 1, true duration 3-6; p XGLM 0.925, p lexical 0.383

## duration: 3-6 called 7+

- **Cantonese-English**: 去日本旅行的時候，我試過用嗰啲免治馬桶，之後竟然感染咗念珠菌。 ‖ It was quite  
  true switch 1, true duration 3-6; p XGLM 0.966, p lexical 0.627
- **Cantonese-English**: 根據Barclays嘅分析，呢個reduction ‖ 可能係  
  true switch 1, true duration 3-6; p XGLM 0.568, p lexical 0.299
- **Philippines-English**: Si Ryo Hirakawa ay magiging reserve driver ng Haas next year, which is a big opportunity for him. Alam niya na makakatulong ito sa kanyang karera, ‖ especially after his  
  true switch 1, true duration 3-6; p XGLM 0.522, p lexical 0.588
- **Philippines-English**: Nagplano si Anna ng movie night kasama ang barkada niya kagabi. ‖ They all agreed  
  true switch 1, true duration 3-6; p XGLM 0.978, p lexical 0.86
- **Hindi-English (romanized)**: Windows Search ‖ bhi ab zyada  
  true switch 1, true duration 3-6; p XGLM 0.467, p lexical 0.216
- **Hindi-English (romanized)**: Woh aksar apne dost ko batata tha ki regular exercise, balanced diet aur positive lifestyle changes se cardiovascular blockage ka risk kam ho sakta hai, ‖ as mentioned in  
  true switch 1, true duration 3-6; p XGLM 0.896, p lexical 0.703
- **Spanish-English**: Durante la elección presidencial, los ciudadanos sintieron mucha incertidumbre por el futuro, ‖ especially regarding climate  
  true switch 1, true duration 3-6; p XGLM 0.83, p lexical 0.351
- **Spanish-English**: Me gusta investigar sobre superfoods y, honestly, ‖ creo que la  
  true switch 1, true duration 3-6; p XGLM 0.743, p lexical 0.561
- **Korean-English**: Mountaintop Studios ‖ 가 폐쇄된다는 게  
  true switch 1, true duration 3-6; p XGLM 0.822, p lexical 0.042
- **Korean-English**: 이번 학기에 새로운 수업을 들을 거예요. ‖ I’m excited to  
  true switch 1, true duration 3-6; p XGLM 0.989, p lexical 0.844
- **Arabic-English**: أنا كنت دائماً أحب التعلم الذاتي، ‖ and I found  
  true switch 1, true duration 3-6; p XGLM 0.788, p lexical 0.405
- **Arabic-English**: الأوضاع صعبة جدًا في غزة الآن. ‖ The news is  
  true switch 1, true duration 3-6; p XGLM 0.994, p lexical 0.845

## duration: 7+ called 1-2

- **Cantonese-English**: 我聽講啟德體育園有個好特別嘅賽事，叫做 ‖ Kai Tak Run  
  true switch 1, true duration 7+; p XGLM 0.624, p lexical 0.029; name-like
- **Cantonese-English**: 八達通最近推出咗一個新app, 佢好方便你儲存所有嘅 ‖ transactions. You should  
  true switch 1, true duration 7+; p XGLM 0.472, p lexical 0.048
- **Philippines-English**: Masaya ang mga fans sa result ng ‖ invitational. Everyone is  
  true switch 1, true duration 7+; p XGLM 0.668, p lexical 0.59
- **Philippines-English**: Nakaka-amaze talaga yung mga ganitong discoveries. I wonder kung paano ito makakaapekto sa ‖ future studies about  
  true switch 1, true duration 7+; p XGLM 0.548, p lexical 0.155
- **Hindi-English (romanized)**: Concert ke beech mein video call ka ‖ scene, it shows  
  true switch 1, true duration 7+; p XGLM 0.621, p lexical 0.64
- **Hindi-English (romanized)**: Bachpan mein science ki books padte hue mujhe hamesha curiosity hoti thi ki yeh cheezein kaise kaam karti hain, ‖ and I used  
  true switch 1, true duration 7+; p XGLM 0.944, p lexical 0.757
- **Spanish-English**: Ayer vi el partido de los Bears contra los Jaguars, ‖ y la verdad  
  true switch 1, true duration 7+; p XGLM 0.46, p lexical 0.778
- **Spanish-English**: La comunidad científica está discutiendo los resultados, ‖ trying to determine  
  true switch 1, true duration 7+; p XGLM 0.871, p lexical 0.535
- **Korean-English**: 미국에서 사람들이 점점 돈을 아껴 쓰는 분위기야, ‖ so even companies  
  true switch 1, true duration 7+; p XGLM 0.98, p lexical 0.544
- **Korean-English**: 주변 친구들도 다들 비슷하게 느꼈어, ‖ buying a home  
  true switch 1, true duration 7+; p XGLM 0.941, p lexical 0.461
- **Arabic-English**: أحيانًا أحس أن الحياة في دول ثانية مختلفة تمامًا عن حياتنا هنا، ‖ especially when I  
  true switch 1, true duration 7+; p XGLM 0.907, p lexical 0.407
- **Arabic-English**: هذه الخاصية ستُسهل التعاون واللعب الجماعي، ‖ which is a  
  true switch 1, true duration 7+; p XGLM 0.962, p lexical 0.405

## duration: 7+ called 3-6

- **Cantonese-English**: 雖然Paul已經39歲，但佢的經驗真係好寶貴，可以幫助Wemby ‖ 搵到更  
  true switch 1, true duration 7+; p XGLM 0.894, p lexical 0.196
- **Cantonese-English**: 你聽日有冇時間去睇新展覽？ ‖ It's about the  
  true switch 1, true duration 7+; p XGLM 0.892, p lexical 0.613
- **Philippines-English**: Ang mga findings ng bagong research ‖ ay magiging mahalaga  
  true switch 1, true duration 7+; p XGLM 0.879, p lexical 0.457
- **Philippines-English**: Ang mga leaders ‖ sa iba't ibang  
  true switch 1, true duration 7+; p XGLM 0.902, p lexical 0.284
- **Hindi-English (romanized)**: Meri friend ne bola tha ki pehle bhi kuch issues hue the players ke selection process mein, but ab Supreme Court ne direct order diya hai, ‖ so hopefully things  
  true switch 1, true duration 7+; p XGLM 0.68, p lexical 0.822
- **Hindi-English (romanized)**: Woh hamesha haste hue kehta tha, "Agar time travel possible hota, ‖ I would go  
  true switch 1, true duration 7+; p XGLM 0.654, p lexical 0.901
- **Spanish-English**: La rivalidad entre los Lakers y los Mavericks ‖ será aún más  
  true switch 1, true duration 7+; p XGLM 0.984, p lexical 0.214
- **Spanish-English**: Vi que Jay-Z ‖ presentó una demanda  
  true switch 1, true duration 7+; p XGLM 0.805, p lexical 0.137
- **Korean-English**: 최근에 성인 ADHD ‖ 에 대한 대규모  
  true switch 1, true duration 7+; p XGLM 0.986, p lexical 0.115
- **Korean-English**: 과학자들은 실험에서 사람들에게 low-frequency sounds ‖ 를 사용해서 그들의  
  true switch 1, true duration 7+; p XGLM 0.933, p lexical 0.092
- **Arabic-English**: كانت الفحوصات الدورية extremely important ‖ لتشخيص المرض في  
  true switch 1, true duration 7+; p XGLM 0.807, p lexical 0.101
- **Arabic-English**: سجلت في الخدمة وجربت الاستشارات الشخصية، honestly ‖ حسيت إنه في  
  true switch 1, true duration 7+; p XGLM 0.501, p lexical 0.048

## false alarm: after punctuation

- **Cantonese-English**: 真係好creative， ‖ but I wonder  
  true switch 0; p XGLM 0.932, p lexical 0.87
- **Cantonese-English**: 聽講加州大學洛杉磯分校嘅研究團隊做呢個研究。 ‖ 佢哋話  
  true switch 0; p XGLM 0.963, p lexical 0.635
- **Philippines-English**: Sabi ng isang kaibigan niya, " ‖ Grabe, P130  
  true switch 0; p XGLM 0.426, p lexical 0.914
- **Philippines-English**: Juventus tried their best pero mas determinado ang PSV, ‖ for sure  
  true switch 0; p XGLM 0.411, p lexical 0.899
- **Hindi-English (romanized)**: Natasa ab apne career par focus karegi, ‖ kyunki moving forward  
  true switch 0; p XGLM 0.88, p lexical 0.91
- **Hindi-English (romanized)**: Aajkal log concerts boycott karne ki baat kar rahe hain, ‖ lekin mujhe lagta  
  true switch 0; p XGLM 0.89, p lexical 0.72
- **Spanish-English**: ¡Exactamente! Parece que estaban cerca del Hole in the Rock, which is a beautiful spot. ‖ Me encantaría visitar  
  true switch 0; p XGLM 0.877, p lexical 0.82
- **Spanish-English**: Siempre he creído que la colaboración entre el sector público y privado es clave, ‖ pero nunca imaginé  
  true switch 0; p XGLM 0.773, p lexical 0.377
- **Korean-English**: 나는 예전에 Al Golden이 노트르담에서 코치로 일하는 걸 뉴스에서 봤었어. ‖ 그때도 그는 정말  
  true switch 0; p XGLM 0.945, p lexical 0.878
- **Korean-English**: 최근 BBC News에서 CCTV 영상을 공개했는데, 그 영상이 정말 "a great example of investigative journalism"라고 생각해. CCTV 덕분에 범인의 침입 경로와 행동이 명확하게 드러났거든. 사실 이런 사건을 보면, ‖ 보안의 중요성을 다시  
  true switch 0; p XGLM 0.518, p lexical 0.46
- **Arabic-English**: الناس غالباً يشوفوا القصص الرومانسية المضحكة كنوع من الهروب، ‖ لكن sometimes they  
  true switch 0; p XGLM 0.916, p lexical 0.505
- **Arabic-English**: هذا الحدث سيجذب جمهورًا كبيرًا، ‖ مما يعني فرصة  
  true switch 0; p XGLM 0.951, p lexical 0.407

## false alarm: no punctuation

- **Cantonese-English**: 我覺得programming啲工作可能會有影響，但擁有AI專業知識嘅人會更加 ‖ 重要  
  true switch 0; p XGLM 0.365, p lexical 0.025
- **Cantonese-English**: 佢仲搭載可拆卸 USB/PWM 擴充座同 ‖ 可拆卸  
  true switch 0; p XGLM 0.428, p lexical 0.019
- **Philippines-English**: Sana ma-try din ito sa tao soon, kasi sabi sa study sa mice pa lang nila ‖ na-test  
  true switch 0; p XGLM 0.377, p lexical 0.079
- **Philippines-English**: Laging important ang teamwork sa ‖ ganitong level ng  
  true switch 0; p XGLM 0.574, p lexical 0.553
- **Hindi-English (romanized)**: Aanand L Rai ka ‖ directorial vision hamesha  
  true switch 0; p XGLM 0.741, p lexical 0.69
- **Hindi-English (romanized)**: Rabiah kal apni dost ki ‖ beti ko kidney  
  true switch 0; p XGLM 0.489, p lexical 0.364
- **Spanish-English**: Siempre ‖ pensé que Indi  
  true switch 0; p XGLM 0.46, p lexical 0.066
- **Spanish-English**: Para el próximo partido, I will train harder ‖ and improve my  
  true switch 0; p XGLM 0.379, p lexical 0.047
- **Korean-English**: 나는 항상 Al Golden의 leadership ‖ style이 마음에  
  true switch 0; p XGLM 0.797, p lexical 0.18
- **Korean-English**: 그 남자는 벌레의 행동을 연구했을 때, unexpected results ‖ made him reconsider  
  true switch 0; p XGLM 0.746, p lexical 0.089
- **Arabic-English**: Vaccination programs ‖ have shown to  
  true switch 0; p XGLM 0.585, p lexical 0.034
- **Arabic-English**: أنا فعلاً استمتعت بمباراة Ja'Marr Chase الأخيرة ضد ‖ الـ Ravens. No  
  true switch 0; p XGLM 0.596, p lexical 0.134

## missed: after punctuation

- **Cantonese-English**: 唔知佢係咪想豁免資產, ‖ but it seems  
  true switch 1, true duration 7+; p XGLM 0.224, p lexical 0.301
- **Cantonese-English**: 有呀，邵初今年真係好出色， ‖ she really stands  
  true switch 1, true duration 3-6; p XGLM 0.284, p lexical 0.333
- **Philippines-English**: Sa kabila ng bagyo, maganda pa rin ang panahon sa ibang lugar. So, it's a good opportunity to enjoy the day outdoors, ‖ pero ingat pa  
  true switch 1, true duration 3-6; p XGLM 0.223, p lexical 0.571
- **Philippines-English**: Nakakainis kasi hindi na priority ng Apple ang optical drives. I have to find another solution for my old discs, ‖ hindi ba  
  true switch 1, true duration 1-2; p XGLM 0.285, p lexical 0.57
- **Hindi-English (romanized)**: Usne apne dosto ko bataya ki New Zealand was ahead of the world, ‖ sabse pehle naye  
  true switch 1, true duration 3-6; p XGLM 0.36, p lexical 0.528
- **Hindi-English (romanized)**: Pichle saal bhi SBI ne kuch naye products introduce kiye the, ‖ lekin is baar  
  true switch 1, true duration 1-2; p XGLM 0.13, p lexical 0.687
- **Spanish-English**: Disney está enfrentando grandes desafíos con su nueva película, 'Snow White'. Según algunos reports, la película podría perder hasta $115 millones. ‖ Crazy, ¿verdad  
  true switch 1, true duration 1-2; p XGLM 0.239, p lexical 0.791
- **Spanish-English**: Después, ‖ she will discuss  
  true switch 1, true duration 3-6; p XGLM 0.026, p lexical 0.296
- **Korean-English**: 리그에서 playoff bye를 받으려면 마지막 경기가 정말 중요하다고 했어. ‖ Everyone's watching the  
  true switch 1, true duration 3-6; p XGLM 0.299, p lexical 0.887
- **Korean-English**: 그녀는 어제 조류 인플루엔자에 대한 뉴스를 보고, 그 내용이 정말 걱정됐다고 했어. 특히 experts are saying that any virus, not just bird flu, could become a pandemic, ‖ 이 말이 기억에  
  true switch 1, true duration 3-6; p XGLM 0.025, p lexical 0.228
- **Arabic-English**: Don Fregulia، ‖ وهو operations section  
  true switch 1, true duration 1-2; p XGLM 0.158, p lexical 0.249
- **Arabic-English**: الحياة في الوطن ليست فقط عن الاقتصاد، ‖ it's also about  
  true switch 1, true duration 7+; p XGLM 0.317, p lexical 0.517

## missed: no punctuation, insertion 1-2

- **Cantonese-English**: 係呀，佢 ‖ IG啲post  
  true switch 1, true duration 1-2; p XGLM 0.016, p lexical 0.016; name-like
- **Cantonese-English**: Sounds interesting! 係咪因為 ‖ chlorophyll  
  true switch 1, true duration 1-2; p XGLM 0.088, p lexical 0.026
- **Philippines-English**: Napansin ko na maraming ‖ factors ang nakakaapekto  
  true switch 1, true duration 1-2; p XGLM 0.331, p lexical 0.119
- **Philippines-English**: Nakakabahala ang mga wildfires dito sa ‖ Los Angeles, ha  
  true switch 1, true duration 1-2; p XGLM 0.303, p lexical 0.412; name-like
- **Hindi-English (romanized)**: Ne Zha 2 ka craze ab ‖ America tak pahunch  
  true switch 1, true duration 1-2; p XGLM 0.219, p lexical 0.184; name-like
- **Hindi-English (romanized)**: Main soch rahi thi ki agar main bhi ek athlete hoti, I would feel really motivated ‖ jab aisi support  
  true switch 1, true duration 1-2; p XGLM 0.18, p lexical 0.098
- **Spanish-English**: Anoche, mientras intentaba dormir, escuché las alertas sobre los ‖ nocturnal twisters que  
  true switch 1, true duration 1-2; p XGLM 0.063, p lexical 0.09
- **Spanish-English**: Aunque sea difícil, voy a denunciar y luchar por un ambiente ‖ safer en el  
  true switch 1, true duration 1-2; p XGLM 0.022, p lexical 0.07
- **Korean-English**: 지난주에 SpaceX의 ‖ Fram2 미션이  
  true switch 1, true duration 1-2; p XGLM 0.234, p lexical 0.15; name-like
- **Korean-English**: 우리 나라도 세계적으로 잘 알려진 건 아니지만, 그래도 그런 식으로 말하는 건 실례라고 생각해. 그 ‖ foreign minister의  
  true switch 1, true duration 1-2; p XGLM 0.094, p lexical 0.056
- **Arabic-English**: الصحيفة سوف تواجه ‖ turmoil كبير بسبب  
  true switch 1, true duration 1-2; p XGLM 0.067, p lexical 0.057
- **Arabic-English**: سيكتشف العلماء في المستقبل ‖ drag marks أقدم  
  true switch 1, true duration 1-2; p XGLM 0.013, p lexical 0.057

## missed: no punctuation, longer

- **Cantonese-English**: Mazie Lee ‖ 提到流  
  true switch 1, true duration 7+; p XGLM 0.241, p lexical 0.087
- **Cantonese-English**: Farley ‖ 喺長安  
  true switch 1, true duration 7+; p XGLM 0.291, p lexical 0.064
- **Philippines-English**: Ang mga eksperto ay magbibigay ng masusing pag-aaral tungkol sa HPV-related ‖ cancers and HIV  
  true switch 1, true duration 3-6; p XGLM 0.043, p lexical 0.145
- **Philippines-English**: Kaya dapat supportive tayo sa ganitong mga developments, dahil ‖ it will help  
  true switch 1, true duration 7+; p XGLM 0.195, p lexical 0.291
- **Hindi-English (romanized)**: Kal maine ek news article padha tha Bihar ke baare mein jahan Prashant Kishore ne bola ki Nitish ‖ Kumar is mentally  
  true switch 1, true duration 3-6; p XGLM 0.196, p lexical 0.219; name-like
- **Hindi-English (romanized)**: Ab jab AMD ka stock ‖ itna tezi se  
  true switch 1, true duration 7+; p XGLM 0.207, p lexical 0.597
- **Spanish-English**: Es interesante cómo Kris ‖ intenta ayudar a  
  true switch 1, true duration 3-6; p XGLM 0.226, p lexical 0.217
- **Spanish-English**: Durante el último ciclo, hubo una caída ‖ similar, but it  
  true switch 1, true duration 3-6; p XGLM 0.005, p lexical 0.064
- **Korean-English**: 팬들은 항상 hope ‖ 을 가지고 있지만  
  true switch 1, true duration 3-6; p XGLM 0.434, p lexical 0.117
- **Korean-English**: 기록상으로 보면 몇몇 수치는 지속 가능해 보이지만, his consistency ‖ 가 앞으로도 계속될지는  
  true switch 1, true duration 3-6; p XGLM 0.005, p lexical 0.061
- **Arabic-English**: لكن من المهم أن نرى كيف ستتعامل Warsaw مع التحديات الحالية بطريقة ‖ more conciliatory compared  
  true switch 1, true duration 3-6; p XGLM 0.19, p lexical 0.042
- **Arabic-English**: كانت ترى أن ‖ Microsoft’s Copilot app  
  true switch 1, true duration 3-6; p XGLM 0.076, p lexical 0.059

## success: mid-clause switch, lexical baseline missed it

- **Cantonese-English**: 好多人信咗嗰個 ‖ rumor，真係  
  true switch 1, true duration 1-2; p XGLM 0.406, p lexical 0.11
- **Cantonese-English**: 係呀！所以唔駛擔心買錯主機，Switch 1 ‖ 代仲有  
  true switch 1, true duration 3-6; p XGLM 0.818, p lexical 0.157
- **Philippines-English**: Ang daming romantic comedies ‖ ngayon, pero this  
  true switch 1, true duration 1-2; p XGLM 0.747, p lexical 0.195
- **Philippines-English**: Nakakatuwang isipin na kahit senior citizen na ako, I still feel hopeful ‖ na may magandang  
  true switch 1, true duration 3-6; p XGLM 0.548, p lexical 0.05
- **Hindi-English (romanized)**: Unke ‖ parents bhi iss  
  true switch 1, true duration 1-2; p XGLM 0.621, p lexical 0.158
- **Hindi-English (romanized)**: Main apne dost ko bhi bataunga ki wo apne bachon ke liye vaccination schedule check ‖ karein. Prevention is  
  true switch 1, true duration 1-2; p XGLM 0.974, p lexical 0.193
- **Spanish-English**: El equipo de científicos de la Universidad de ‖ Carolina del Norte  
  true switch 1, true duration 1-2; p XGLM 0.403, p lexical 0.084; name-like
- **Spanish-English**: Estoy muy emocionada por los avances en la exploración espacial que India está logrando. Next year, I will follow todas las misiones nuevas de ISRO ‖ con mucho interés  
  true switch 1, true duration 3-6; p XGLM 0.695, p lexical 0.166
- **Korean-English**: 이번 슈퍼볼에서 Lauren Daigle이 공연한다는 사실이 진짜 화제야, especially since she's known for her Christian music background. 많은 사람들이 그녀의 무대에 대해 기대하고 있어, 그리고 ‖ it might introduce  
  true switch 1, true duration 7+; p XGLM 0.509, p lexical 0.06
- **Korean-English**: 예전에는 그런 브랜드가 아주 strong ‖ 한 이미지로 남아  
  true switch 1, true duration 3-6; p XGLM 0.854, p lexical 0.188
- **Arabic-English**: كانت السيدة فاطمة تقرأ عن مشروع Haven-1 ‖ الجديد في المجلة  
  true switch 1, true duration 7+; p XGLM 0.878, p lexical 0.086
- **Arabic-English**: هذا المشروع الجديد يركز على healthy ingredients ‖ لتزويد الجسم بالطاقة  
  true switch 1, true duration 3-6; p XGLM 0.865, p lexical 0.069
