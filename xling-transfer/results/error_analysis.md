# Error analysis of `xlmr-main` (24854 errors over 15 languages x 5010 test pairs)

## Linguistic category (rules applied to the English pair)

| category | errors | share of errors | error rate in category |
|---|---|---|---|
| other | 9796 | 39.4% | 39.2% |
| negation in hypothesis | 4066 | 16.4% | 23.8% |
| quantifier / comparison | 3584 | 14.4% | 33.6% |
| low overlap (paraphrase / world knowledge) | 3083 | 12.4% | 33.6% |
| number / quantity mismatch | 2330 | 9.4% | 30.3% |
| high lexical overlap | 1831 | 7.4% | 36.2% |
| long premise (>35 words) | 164 | 0.7% | 33.1% |

## Gold -> predicted confusion (all errors)

| gold \ predicted | entailment | neutral | contradiction |
|---|---|---|---|
| entailment | - | 8626 | 3821 |
| neutral | 1589 | - | 4190 |
| contradiction | 1172 | 5456 | - |

## Origin: shared with English vs transfer-induced

| lang | errors | shared (also wrong in English) | transfer (right in English) | transfer share |
|---|---|---|---|---|
| en | 1229 | 1229 | 0 | 0% |
| fr | 1439 | 835 | 604 | 42% |
| es | 1406 | 876 | 530 | 38% |
| de | 1589 | 907 | 682 | 43% |
| el | 1605 | 870 | 735 | 46% |
| bg | 1476 | 870 | 606 | 41% |
| ru | 1630 | 829 | 801 | 49% |
| tr | 1690 | 849 | 841 | 50% |
| ar | 1760 | 856 | 904 | 51% |
| vi | 1597 | 863 | 734 | 46% |
| th | 1819 | 874 | 945 | 52% |
| zh | 1722 | 853 | 869 | 50% |
| hi | 1865 | 888 | 977 | 52% |
| sw | 2016 | 844 | 1172 | 58% |
| ur | 2011 | 869 | 1142 | 57% |

Overall 46.4% of errors are transfer-induced.

## Category mix: transfer-induced errors, near vs far languages

| category | near langs (fr es de bg ru el) | far langs (th sw ur hi ar zh tr vi) |
|---|---|---|
| other | 42.1% | 41.5% |
| negation in hypothesis | 15.6% | 16.7% |
| quantifier / comparison | 13.5% | 13.3% |
| low overlap (paraphrase / world knowledge) | 10.5% | 10.3% |
| number / quantity mismatch | 7.5% | 7.4% |
| high lexical overlap | 10.2% | 10.3% |
| long premise (>35 words) | 0.6% | 0.5% |

## Qualitative examples (random, seed 0; target text with the English original)

### other

- **th** gold *neutral* / predicted *contradiction* (transfer)
  - premise: จากระเบียงแบบโกธิกที่อยู่ตรงกลางของเมือง, ข้างหอระฆังขนาดใหญ่ในปีศรรตวรรตที่ 13, บันได 90 ขั้นนําคุณไปยังวิหารศักดิ์สิทธิ์ประตูทองแดงในปีศตวรรษที่ 11
  - hypothesis: บันไดนําไปถึงจุดสูงสุดในโบสถ์
  - EN: From a Gothic portico in the middle of town, beside the massive 13th-acentury campanile, a staircase of 90 steps takes you down to the sanctuary's 11th-century bronze doors. // The steps go up to the highest point in the church.
- **ar** gold *contradiction* / predicted *neutral* (transfer)
  - premise: وباعتبارك عضوًا في الدائرة الداخلية ، يمكنك أن تتوقع بعضًا من أفضل المقاعد في جناح المراجعة لأعظم احتفالية للديمقراطية في العالم --الافتتاحية الرئاسية الأمريكية الثانية والخمسين.
  - hypothesis: غرض تنصيب الرئيس الأمريكي هو الاحتفال بدكتاتورية العالم.
  - EN: As an Inner Circle member you can expect some of the finest seats on the reviewing stand for the world's greatest celebration of democracy --the 52nd American Presidential Inauguration. // The purpose of the American Presidential Inauguration is to celebrate the dictatorships of the world
- **sw** gold *neutral* / predicted *entailment* (transfer)
  - premise: Matofali ya Adobe yanajengwa kwa mchanganyiko wa udongo na mchanga, wakati mwingine huitwa matunda ya udongo, na hukaushwa polepole na joto la jua
  - hypothesis: Tofali za Adobe zafaa zitengezwe palipo kavu na joto.
  - EN: Adobe bricks are made from a mixture of clay and sand, sometimes just called mud-straw, and are slowly dried by the heat of the sun. // Adobe bricks should be made in hot, dry places.
### negation in hypothesis

- **fr** gold *entailment* / predicted *contradiction* (shared)
  - premise: Ogle l'arracha avec un juron.
  - hypothesis: Ogle ne resta pas silencieux quand il l'arracha.
  - EN: Ogle wrenched it free, with an oath. // Ogle did not stay quiet when he wrenched it free.
- **es** gold *neutral* / predicted *contradiction* (shared)
  - premise: Por ejemplo, palabras como erale (lo que está sucediendo u O.K.)
  - hypothesis: Erale no es una palabra de uso común.
  - EN: For example, such words as erale (what's happening, or O.K.) // Erale is not a commonly used word.
- **fr** gold *entailment* / predicted *neutral* (shared)
  - premise: À la différence des autres théâtres à but non lucratif de la ville, nos acteurs vivent de leur art.
  - hypothesis: Il y a plus d'un théâtre à but non lucratif dans la ville.
  - EN: Unlike other not-for-profit theatres in the city, our actors make their living from their craft. // There is more than one not-for-profit theater in the city.
### quantifier / comparison

- **th** gold *neutral* / predicted *contradiction* (transfer)
  - premise: กลุ่มคณะประชุมรายเดือนเพื่อหารือเกี่ยวกับสถานะของโครงการริเริ่มที่ได้อภิปรายไปก่อนหน้านี้ และ/หรือที่ได้ดําเนินการแล้ว รวมทั้งเพื่อนําเสนอและอภิปรายเกี่ยวกับปัญหาในปัจจุบันและแนวโน้มโครงการริเริ่มในอนาคต
  - hypothesis: สมาชิกในกลุ่มหลายคนคิดว่าการประชุมรายเดือนเป็นสิ่งไม่จําเป็น
  - EN: The group meets monthly to discuss the status of previously discussed and/or implemented initiatives and to propose and discuss current problems and potential initiatives. // Many group members think that monthly meetings are unnecessary.
- **ar** gold *entailment* / predicted *contradiction* (transfer)
  - premise: وأخيرًا ، يبدو أن الكثافة البريدية هي محرك أكثر أهمية لتكاليف تسليم وحدة الشارع مقارنة بالحجم في النطاقات الفعلية في فرنسا والولايات المتحدة.
  - hypothesis: تؤثر الكثافة البريدية على تكاليف التوصيل أكثر من الحجم.
  - EN: Finally, postal density appears to be a more important driver of unit street delivery costs than volume over the actual ranges in France and the U.S. // Postal density impacts delivery costs more than volume.
- **sw** gold *neutral* / predicted *entailment* (transfer)
  - premise: Sehemu moja ya majeshi ni kikosi cha ujenzi, ambacho kilikuwa kimefupishwa mpaka C.B.
  - hypothesis: Bata la Ujenzi ni moja ya matawi muhimu ya jeshi.
  - EN: One segment of the armed forces is the Construction Batallion, which was quickly abbreviated to C.B. // The Construction Batallion is one of the most important branches of the armed forces.
### low overlap (paraphrase / world knowledge)

- **zh** gold *entailment* / predicted *neutral* (shared)
  - premise: 请不要滑到我们已失效的捐助者名单上。
  - hypothesis: 如果你停止捐赠,这将是很羞耻的事情。
  - EN: Please do not slide on to our lapsed donor list. // It would be a shame if you stopped donating.
- **vi** gold *entailment* / predicted *neutral* (transfer)
  - premise: Vì vậy, ông, chúng tôi sống trong khu vực này.
  - hypothesis: Nhà của chúng tôi đã ở đây.
  - EN: So he, we lived in this area. // Our home was around here.
- **th** gold *entailment* / predicted *neutral* (transfer)
  - premise: การประนีประนอมและสัญญาผูกมัดของชีวิตภายใต้กฏหมายนั้นแทบจะฟังไม่ขึ้นสําหรับเหล่าปัจเจกบุคคลที่อยู่ลําพังและหมกมุ่นอยู่กับค่านิยมและความต้องการของตนเอง
  - hypothesis: ชีวิตมีสิ่งที่คุณต้องทํา
  - EN: The compromises and obligations of life under the law hardly makes sense to individuals standing alone, preoccupied by their own values and their own needs. // Life has things you have to do.
### number / quantity mismatch

- **hi** gold *neutral* / predicted *contradiction* (transfer)
  - premise: प्रतिभागियों के 80% की वृद्धि हुई संघर्ष समाधान कौशल की रिपोर्ट करेंगे
  - hypothesis: वहाँ 100 से अधिक व्यक्तियों ने भागीदारी की।
  - EN: 80% of participants will report increased conflict resolution skills. // There were over 100 individual participants.
- **th** gold *contradiction* / predicted *neutral* (shared)
  - premise: เรายังต้องการ 200,000 ดอลล่าห์จากผู้ติดติดตามและผู้บริจาคอย่างคุณ
  - hypothesis: เราบรรลุเป้าหมายแล้ว,ได้มากกว่า 17,380 ดอลล่า! ขอบคุณทุกคนที่บริจาคเงิน
  - EN: We still have more than $200,000 left to raise from subscribers and donors such as yourself. // We have reached our goal, going over $17,380!, thanks to people like yourself making donations.
- **bg** gold *contradiction* / predicted *neutral* (shared)
  - premise: да, точно това направих днес, аз имам Darkman, виждали ли сте, аз още не съм, но предполагам, че ще го гледам тази вечер
  - hypothesis: Вече съм виждал Darkman около 4 пъти.
  - EN: yeah that's what i i just did today i got uh Darkman have you seen that uh i haven't i'll guess i'll watch it tonight // I have already seen Darkman about 4 times.