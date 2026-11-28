#ifndef C_NET_LAYER_SELF_ATTENTION_H
#define C_NET_LAYER_SELF_ATTENTION_H

//****************************************************************************************************
//\file Слой самовнимания
//****************************************************************************************************

//****************************************************************************************************
//подключаемые библиотеки
//****************************************************************************************************
#include <stdio.h>
#include <fstream>
#include <vector>
#include <math.h>
#include <memory>

#include "../common/idatastream.h"
#include "inetlayer.cu.h"
#include "../cuda/tensor.cu.h"
#include "neuron.cu.h"
#include "../common/crandom.h"

#include "cnetlayerlinear.cu.h"
#include "cnetlayersplitter.cu.h"

#include "cnetlayerconvolutioninput.cu.h"

//****************************************************************************************************
//макроопределения
//****************************************************************************************************

//****************************************************************************************************
//константы
//****************************************************************************************************

//****************************************************************************************************
//предварительные объявления
//****************************************************************************************************

//****************************************************************************************************
//! Слой самовнимания
//****************************************************************************************************
template<class type_t>
class CNetLayerSelfAttention:public INetLayer<type_t>
{
 public:
  //-перечисления---------------------------------------------------------------------------------------
  //-структуры------------------------------------------------------------------------------------------
  //-константы------------------------------------------------------------------------------------------
 private:
  //-переменные-----------------------------------------------------------------------------------------
  INetLayer<type_t> *PrevLayerPtr;///<указатель на предшествующий слой (либо NULL)
  INetLayer<type_t> *NextLayerPtr;///<указатель на последующий слой (либо NULL)

  uint32_t BatchSize;///<размер пакета для обучения

  uint32_t InputSize_X;///<размер входного тензора по X
  uint32_t InputSize_Y;///<размер входного тензора по Y
  uint32_t InputSize_Z;///<размер входного тензора по Z

  uint32_t OutputSize_X;///<размер выходного тензора по X
  uint32_t OutputSize_Y;///<размер выходного тензора по Y
  uint32_t OutputSize_Z;///<размер выходного тензора по Z

  uint32_t TSize;///<размерность входа слоя внимания

  //структура слоя
  CTensor<type_t> cTensor_Wq;
  CTensor<type_t> cTensor_Wk;
  CTensor<type_t> cTensor_Wv;

  CTensor<type_t> cTensor_Wq_EMA;
  CTensor<type_t> cTensor_Wk_EMA;
  CTensor<type_t> cTensor_Wv_EMA;

  CTensor<type_t> cTensor_Bq;
  CTensor<type_t> cTensor_Bk;
  CTensor<type_t> cTensor_Bv;

  CTensor<type_t> cTensor_Bq_EMA;
  CTensor<type_t> cTensor_Bk_EMA;
  CTensor<type_t> cTensor_Bv_EMA;

  CTensor<type_t> cTensor_Bq_Batch;///<рабочая копия смещения, размноженная по батчу [Batch,1,1,D]
  CTensor<type_t> cTensor_Bk_Batch;
  CTensor<type_t> cTensor_Bv_Batch;

  CTensor<type_t> cTensor_Qh;
  CTensor<type_t> cTensor_Kh;
  CTensor<type_t> cTensor_Vh;

  CTensor<type_t> cTensor_Oh;

  CTensor<type_t> cTensor_H;///<выходной тензор

  std::shared_ptr<INetLayer<type_t> > iNetLayer_SoftMaxInput;
  std::shared_ptr<INetLayer<type_t> > iNetLayer_SoftMax;

  uint32_t NumberOfHead;///<количество голов внимания слоя
  uint32_t HeadDimension;///<размер одной головы внимания

  bool ApplyCausalMask;///<можно ли использовать каузальную маску

  //тензоры, используемые при обучении
  CTensor<type_t> cTensor_Delta;///<градиент выхода слоя dH [Batch,1,T,D]

  CTensor<type_t> cTensor_dP;///<градиент матрицы внимания (вход softmax) [Batch,h,T,T]
  CTensor<type_t> cTensor_dSh;///<градиент Sh после масштабирования [Batch,h,T,T]

  CTensor<type_t> cTensor_dQh;///<градиент Qh [Batch,h,T,Dk]
  CTensor<type_t> cTensor_dKh;///<градиент Kh [Batch,h,T,Dk]
  CTensor<type_t> cTensor_dVh;///<градиент Vh [Batch,h,T,Dk]

  CTensor<type_t> cTensor_dQ;///<градиент Q [Batch,1,T,D]
  CTensor<type_t> cTensor_dK;///<градиент K [Batch,1,T,D]
  CTensor<type_t> cTensor_dV;///<градиент V [Batch,1,T,D]

  CTensor<type_t> cTensor_dWq;///<градиент Wq [1,1,D,D]
  CTensor<type_t> cTensor_dWk;///<градиент Wk [1,1,D,D]
  CTensor<type_t> cTensor_dWv;///<градиент Wv [1,1,D,D]

  CTensor<type_t> cTensor_dWq_Batch;///<градиент Wq по каждому элементу батча [Batch,1,D,D] (для редукции)
  CTensor<type_t> cTensor_dWk_Batch;///<градиент Wk по каждому элементу батча [Batch,1,D,D]
  CTensor<type_t> cTensor_dWv_Batch;///<градиент Wv по каждому элементу батча [Batch,1,D,D]

  CTensor<type_t> cTensor_dBq_Batch;///<частичные градиенты смещения: сумма по токенам для каждого w [Batch,1,1,D]
  CTensor<type_t> cTensor_dBk_Batch;
  CTensor<type_t> cTensor_dBv_Batch;

  CTensor<type_t> cTensor_dBq;///<суммарный градиент смещения [1,1,1,D]
  CTensor<type_t> cTensor_dBk;
  CTensor<type_t> cTensor_dBv;

  CTensor<type_t> cTensor_M_Bq;///<моменты Adam для смещений [1,1,1,D]
  CTensor<type_t> cTensor_V_Bq;
  CTensor<type_t> cTensor_M_Bk;
  CTensor<type_t> cTensor_V_Bk;
  CTensor<type_t> cTensor_M_Bv;
  CTensor<type_t> cTensor_V_Bv;

  CTensor<type_t> cTensor_Ones;///<константный вектор единиц [Batch,1,T,1] для редукции суммы по токенам

  CTensor<type_t> cTensor_dX;///<временный тензор: dQ@Wq.T [Batch,1,T,D]
  CTensor<type_t> cTensor_dX2;///<временный тензор: dK@Wk.T / dV@Wv.T [Batch,1,T,D]

  //моменты Adam для весов
  CTensor<type_t> cTensor_M_Wq;
  CTensor<type_t> cTensor_V_Wq;
  CTensor<type_t> cTensor_M_Wk;
  CTensor<type_t> cTensor_V_Wk;
  CTensor<type_t> cTensor_M_Wv;
  CTensor<type_t> cTensor_V_Wv;

  using INetLayer<type_t>::Beta1;///<параметры алгоритма Adam
  using INetLayer<type_t>::Beta2;
  using INetLayer<type_t>::Epsilon;
  //режим усреднения
  using INetLayer<type_t>::EMAEnabled;
  using INetLayer<type_t>::UseEMA;
  using INetLayer<type_t>::EMA_K;
  //ограничение нормы
  using INetLayer<type_t>::ClipByNormThresHold;///<ограничение нормы
  using INetLayer<type_t>::InferenceMode;
 public:
  //-конструктор----------------------------------------------------------------------------------------
  CNetLayerSelfAttention(uint32_t head,bool apply_causal_mask,INetLayer<type_t> *prev_layer_ptr=NULL,uint32_t batch_size=1);
  CNetLayerSelfAttention(void);
  //-деструктор-----------------------------------------------------------------------------------------
  ~CNetLayerSelfAttention();
 public:
  //-открытые функции-----------------------------------------------------------------------------------
  void Create(uint32_t head,bool apply_causal_mask,INetLayer<type_t> *prev_layer_ptr=NULL,uint32_t batch_size=1);///<создать слой
  void Reset(type_t scale=1);///<выполнить инициализацию слоя
  void SetOutput(CTensor<type_t> &output);///<задать выход слоя
  void GetOutput(CTensor<type_t> &output);///<получить выход слоя
  void Forward(void);///<выполнить прямой проход по слою
  CTensor<type_t>& GetOutputTensor(void);///<получить ссылку на выходной тензор
  void SetNextLayerPtr(INetLayer<type_t> *next_layer_ptr);///<задать указатель на последующий слой
  bool Save(IDataStream *iDataStream_Ptr);///<сохранить параметры слоя
  bool Load(IDataStream *iDataStream_Ptr,bool check_size=false);///<загрузить параметры слоя
  bool SaveTrainingParam(IDataStream *iDataStream_Ptr);///<сохранить параметры обучения слоя
  bool LoadTrainingParam(IDataStream *iDataStream_Ptr);///<загрузить параметры обучения слоя

  void TrainingStart(void);///<начать процесс обучения
  void TrainingStop(void);///<завершить процесс обучения
  void TrainingBackward(bool create_delta_weight=true);///<выполнить обратный проход по сети для обучения
  void TrainingResetDeltaWeight(void);///<сбросить поправки к весам
  void TrainingUpdateWeight(double speed,double iteration,double batch_scale=1);///<выполнить обновления весов
  CTensor<type_t>& GetDeltaTensor(void);///<получить ссылку на тензор дельты слоя

  void ClipWeight(type_t min,type_t max);///<ограничить веса в диапазон

  void SetTimeStep(uint32_t index,uint32_t time_step);///<задать временной шаг

  void PrintInputTensorSize(const std::string &name);///<вывести размерность входного тензора слоя
  void PrintOutputTensorSize(const std::string &name);///<вывести размерность выходного тензора слоя

  void EnableEMA(bool state);///<разрешить/запретить использование усреднённых весов
  bool LoadEMAWeight(IDataStream *iDataStream_Ptr,bool check_size=false);///<загрузить усреднённые веса
  bool SaveEMAWeight(IDataStream *iDataStream_Ptr);///<сохранить усреднённые веса

  void SetInferenceMode(bool state) override;///<включить режим вывода

  static bool Test(void);///<тест слоя
 protected:
  //-закрытые функции-----------------------------------------------------------------------------------
};

//****************************************************************************************************
//конструктор и деструктор
//****************************************************************************************************

//----------------------------------------------------------------------------------------------------
//!конструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CNetLayerSelfAttention<type_t>::CNetLayerSelfAttention(uint32_t head,bool apply_causal_mask,INetLayer<type_t> *prev_layer_ptr,uint32_t batch_size)
{
 Create(head,apply_causal_mask,prev_layer_ptr,batch_size);
}
//----------------------------------------------------------------------------------------------------
//!конструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CNetLayerSelfAttention<type_t>::CNetLayerSelfAttention(void)
{
 Create(1,false,NULL,1);
}
//----------------------------------------------------------------------------------------------------
//!деструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CNetLayerSelfAttention<type_t>::~CNetLayerSelfAttention()
{
}

//****************************************************************************************************
//закрытые функции
//****************************************************************************************************

//****************************************************************************************************
//открытые функции
//****************************************************************************************************

//----------------------------------------------------------------------------------------------------
/*!создать слой
\param[in] prev_layer_ptr Указатель на класс предшествующего слоя
\param[in] batch_size Количество элементов минипакета
\return Ничего не возвращается
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::Create(uint32_t head,bool apply_causal_mask,INetLayer<type_t> *prev_layer_ptr,uint32_t batch_size)
{
 PrevLayerPtr=prev_layer_ptr;
 NextLayerPtr=NULL;
 BatchSize=batch_size;
 ApplyCausalMask=apply_causal_mask;

 NumberOfHead=head;
 if (PrevLayerPtr==NULL) throw("Слой самовнимания не может быть входным!");//слой без предшествующего считается входным
 //запомним размеры входного тензора, чтобы потом всегда к ним приводить
 InputSize_X=PrevLayerPtr->GetOutputTensor().GetSizeX();
 InputSize_Y=PrevLayerPtr->GetOutputTensor().GetSizeY();
 InputSize_Z=PrevLayerPtr->GetOutputTensor().GetSizeZ();
 if (InputSize_Z!=1) throw("Входной тензор слоя самовнимания должен быть единичного размера по Z!");

 if (InputSize_X%head!=0) throw("Размерность по X слоя самовнимания не кратна количеству голов внимания!");

 HeadDimension=InputSize_X/head;//размер одной головы внимания

 NextLayerPtr=NULL;

 //размер выходного тензора
 OutputSize_X=InputSize_X;
 OutputSize_Y=InputSize_Y;
 OutputSize_Z=1;

 TSize=InputSize_Y;

 //создаём слой
 cTensor_Wq=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_Wk=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_Wv=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);

 cTensor_Bq=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_Bk=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_Bv=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);

 cTensor_Qh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);
 cTensor_Kh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);
 cTensor_Vh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);

 cTensor_Oh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);

 iNetLayer_SoftMaxInput=std::shared_ptr<INetLayer<type_t>>(new CNetLayerConvolutionInput<type_t>(NumberOfHead,TSize,TSize,BatchSize));
 iNetLayer_SoftMax=std::shared_ptr<INetLayer<type_t>>(new CNetLayerSoftMax<type_t>(iNetLayer_SoftMaxInput.get(),BatchSize));

 //создаём выходные тензоры
 cTensor_H=CTensor<type_t>(BatchSize,1,TSize,NumberOfHead*HeadDimension);
 //задаём предшествующему слою, что мы его последующий слой
 PrevLayerPtr->SetNextLayerPtr(this);
}
//----------------------------------------------------------------------------------------------------
/*!выполнить инициализацию слоя
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::Reset(type_t scale)
{
 type_t size=static_cast<type_t>(cTensor_Wq.GetSizeX()*cTensor_Wq.GetSizeY());
 type_t koeff=static_cast<type_t>(sqrt(6.0/size));

 //веса матриц внимания
 for(uint32_t y=0;y<cTensor_Wq.GetSizeY();y++)
 {
  for(uint32_t x=0;x<cTensor_Wq.GetSizeX();x++)
  {
   //используем метод инициализации He (Ге)
   type_t rnd=static_cast<type_t>(CRandom<type_t>::GetRandValue(2.0)-1.0);
   type_t init=rnd*koeff;
   init*=scale;
   cTensor_Wq.SetElement(0,0,y,x,init);

   rnd=static_cast<type_t>(CRandom<type_t>::GetRandValue(2.0)-1.0);
   init=rnd*koeff;
   init*=scale;

   cTensor_Wk.SetElement(0,0,y,x,init);

   rnd=static_cast<type_t>(CRandom<type_t>::GetRandValue(2.0)-1.0);
   init=rnd*koeff;
   init*=scale;
   cTensor_Wv.SetElement(0,0,y,x,init);
  }
 }
 CTensorMath<type_t>::Fill(cTensor_Bq,0);
 CTensorMath<type_t>::Fill(cTensor_Bk,0);
 CTensorMath<type_t>::Fill(cTensor_Bv,0);

 iNetLayer_SoftMaxInput->Reset(scale);
 iNetLayer_SoftMax->Reset(scale);
}
//----------------------------------------------------------------------------------------------------
/*!задать выход слоя
\param[in] output Матрица задаваемых выходных значений (H)
\return Ничего не возвращается
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::SetOutput(CTensor<type_t> &output)
{
 cTensor_H.RestoreSize();
 if (output.GetSizeX()!=cTensor_H.GetSizeX()) throw("void CNetLayerSelfAttention<type_t>::SetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 if (output.GetSizeY()!=cTensor_H.GetSizeY()) throw("void CNetLayerSelfAttention<type_t>::SetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 if (output.GetSizeZ()!=cTensor_H.GetSizeZ()) throw("void CNetLayerSelfAttention<type_t>::SetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 if (output.GetSizeW()!=cTensor_H.GetSizeW()) throw("void CNetLayerSelfAttention<type_t>::SetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 cTensor_H=output;
}
//----------------------------------------------------------------------------------------------------
/*!задать выход слоя
\param[out] output Матрица возвращаемых выходных значений (H)
\return Ничего не возвращается
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::GetOutput(CTensor<type_t> &output)
{
 cTensor_H.RestoreSize();
 if (output.GetSizeX()!=cTensor_H.GetSizeX()) throw("void CNetLayerSelfAttention<type_t>::GetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 if (output.GetSizeY()!=cTensor_H.GetSizeY()) throw("void CNetLayerSelfAttention<type_t>::GetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 if (output.GetSizeZ()!=cTensor_H.GetSizeZ()) throw("void CNetLayerSelfAttention<type_t>::GetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 if (output.GetSizeW()!=cTensor_H.GetSizeW()) throw("void CNetLayerSelfAttention<type_t>::GetOutput(CTensor<type_t> &output) - ошибка размерности тензора output!");
 output=cTensor_H;
}
//----------------------------------------------------------------------------------------------------
///!выполнить прямой проход по слою
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::Forward(void)
{
 cTensor_H.RestoreSize();
 //считаем внимание
 if (UseEMA==true && InferenceMode==true)
 {
  CTensorAttention<type_t>::MulAttentionTranspose(cTensor_Qh,PrevLayerPtr->GetOutputTensor(),cTensor_Wq_EMA,cTensor_Bq_EMA);
  CTensorAttention<type_t>::MulAttentionTranspose(cTensor_Kh,PrevLayerPtr->GetOutputTensor(),cTensor_Wk_EMA,cTensor_Bk_EMA);
  CTensorAttention<type_t>::MulAttentionTranspose(cTensor_Vh,PrevLayerPtr->GetOutputTensor(),cTensor_Wv_EMA,cTensor_Bv_EMA);
 }
 else
 {
  CTensorAttention<type_t>::MulAttentionTranspose(cTensor_Qh,PrevLayerPtr->GetOutputTensor(),cTensor_Wq,cTensor_Bq);
  CTensorAttention<type_t>::MulAttentionTranspose(cTensor_Kh,PrevLayerPtr->GetOutputTensor(),cTensor_Wk,cTensor_Bk);
  CTensorAttention<type_t>::MulAttentionTranspose(cTensor_Vh,PrevLayerPtr->GetOutputTensor(),cTensor_Wv,cTensor_Bv);
 }

 //каждую голову нужно обрабатывать отдельно
 //заполняем матрицы с перестановкой осей Z и Y и изменением размерности

 CTensorMath<type_t>::RightTransposeMul(iNetLayer_SoftMaxInput->GetOutputTensor(),cTensor_Qh,cTensor_Kh);
 CTensorMath<type_t>::Mul(iNetLayer_SoftMaxInput->GetOutputTensor(),iNetLayer_SoftMaxInput->GetOutputTensor(),1.0/sqrtf(HeadDimension));

 //здесь можно задать каузальную маску, если она нужна
 if (ApplyCausalMask==true) CTensorAttention<type_t>::SetCausalMask(iNetLayer_SoftMaxInput->GetOutputTensor());

 iNetLayer_SoftMaxInput->Forward();
 iNetLayer_SoftMax->Forward();

 CTensorMath<type_t>::Mul(cTensor_Oh,iNetLayer_SoftMax->GetOutputTensor(),cTensor_Vh);
 CTensorAttention<type_t>::AttentionUnion(cTensor_H,cTensor_Oh);
}
//----------------------------------------------------------------------------------------------------
/*!получить ссылку на выходной тензор
\return Ссылка на матрицу выхода слоя
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
CTensor<type_t>& CNetLayerSelfAttention<type_t>::GetOutputTensor(void)
{
 cTensor_H.RestoreSize();
 return(cTensor_H);
}
//----------------------------------------------------------------------------------------------------
/*!задать указатель на последующий слой
\param[in] next_layer_ptr Указатель на последующий слой
\return Ничего не возвращается
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::SetNextLayerPtr(INetLayer<type_t> *next_layer_ptr)
{
 NextLayerPtr=next_layer_ptr;
}
//----------------------------------------------------------------------------------------------------
/*!сохранить параметры слоя
\param[in] iDataStream_Ptr Указатель на класс ввода-вывода
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::Save(IDataStream *iDataStream_Ptr)
{
 cTensor_Wq.Save(iDataStream_Ptr);
 cTensor_Wk.Save(iDataStream_Ptr);
 cTensor_Wv.Save(iDataStream_Ptr);
 cTensor_Bq.Save(iDataStream_Ptr);
 cTensor_Bk.Save(iDataStream_Ptr);
 cTensor_Bv.Save(iDataStream_Ptr);

 iNetLayer_SoftMaxInput->Save(iDataStream_Ptr);
 iNetLayer_SoftMax->Save(iDataStream_Ptr);

 return(true);
}
//----------------------------------------------------------------------------------------------------
/*!загрузить параметры слоя
\param[in] iDataStream_Ptr Указатель на класс ввода-вывода
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::Load(IDataStream *iDataStream_Ptr,bool check_size)
{
 cTensor_Wq.Load(iDataStream_Ptr,check_size);
 cTensor_Wk.Load(iDataStream_Ptr,check_size);
 cTensor_Wv.Load(iDataStream_Ptr,check_size);
 cTensor_Bq.Load(iDataStream_Ptr,check_size);
 cTensor_Bk.Load(iDataStream_Ptr,check_size);
 cTensor_Bv.Load(iDataStream_Ptr,check_size);

 iNetLayer_SoftMaxInput->Load(iDataStream_Ptr,check_size);
 iNetLayer_SoftMax->Load(iDataStream_Ptr,check_size);

 return(true);
}
//----------------------------------------------------------------------------------------------------
/*!сохранить параметры обучения слоя
\param[in] iDataStream_Ptr Указатель на класс ввода-вывода
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::SaveTrainingParam(IDataStream *iDataStream_Ptr)
{
 cTensor_M_Wq.Save(iDataStream_Ptr);
 cTensor_V_Wq.Save(iDataStream_Ptr);
 cTensor_M_Wk.Save(iDataStream_Ptr);
 cTensor_V_Wk.Save(iDataStream_Ptr);
 cTensor_M_Wv.Save(iDataStream_Ptr);
 cTensor_V_Wv.Save(iDataStream_Ptr);

 cTensor_M_Bq.Save(iDataStream_Ptr);
 cTensor_V_Bq.Save(iDataStream_Ptr);
 cTensor_M_Bk.Save(iDataStream_Ptr);
 cTensor_V_Bk.Save(iDataStream_Ptr);
 cTensor_M_Bv.Save(iDataStream_Ptr);
 cTensor_V_Bv.Save(iDataStream_Ptr);

 iNetLayer_SoftMaxInput->SaveTrainingParam(iDataStream_Ptr);
 iNetLayer_SoftMax->SaveTrainingParam(iDataStream_Ptr);

 return(true);
}
//----------------------------------------------------------------------------------------------------
/*!загрузить параметры обучения слоя
\param[in] iDataStream_Ptr Указатель на класс ввода-вывода
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::LoadTrainingParam(IDataStream *iDataStream_Ptr)
{
 cTensor_M_Wq.Load(iDataStream_Ptr);
 cTensor_V_Wq.Load(iDataStream_Ptr);
 cTensor_M_Wk.Load(iDataStream_Ptr);
 cTensor_V_Wk.Load(iDataStream_Ptr);
 cTensor_M_Wv.Load(iDataStream_Ptr);
 cTensor_V_Wv.Load(iDataStream_Ptr);

 cTensor_M_Bq.Load(iDataStream_Ptr);
 cTensor_V_Bq.Load(iDataStream_Ptr);
 cTensor_M_Bk.Load(iDataStream_Ptr);
 cTensor_V_Bk.Load(iDataStream_Ptr);
 cTensor_M_Bv.Load(iDataStream_Ptr);
 cTensor_V_Bv.Load(iDataStream_Ptr);

 iNetLayer_SoftMaxInput->LoadTrainingParam(iDataStream_Ptr);
 iNetLayer_SoftMax->LoadTrainingParam(iDataStream_Ptr);

 return(true);
}
//----------------------------------------------------------------------------------------------------
/*!начать процесс обучения
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::TrainingStart(void)
{
 cTensor_H.RestoreSize();

 iNetLayer_SoftMaxInput->TrainingStart();
 iNetLayer_SoftMax->TrainingStart();

 //создаём все вспомогательные тензоры
 cTensor_Delta=cTensor_H;

 //параметры Adam
 cTensor_M_Wq=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_M_Wk=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_M_Wv=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_V_Wq=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_V_Wk=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_V_Wv=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);

 cTensor_M_Bq=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_V_Bq=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_M_Bk=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_V_Bk=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_M_Bv=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_V_Bv=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);

 CTensorMath<type_t>::Fill(cTensor_M_Wq,0);
 CTensorMath<type_t>::Fill(cTensor_V_Wq,0);
 CTensorMath<type_t>::Fill(cTensor_M_Wk,0);
 CTensorMath<type_t>::Fill(cTensor_V_Wk,0);
 CTensorMath<type_t>::Fill(cTensor_M_Wv,0);
 CTensorMath<type_t>::Fill(cTensor_V_Wv,0);

 CTensorMath<type_t>::Fill(cTensor_M_Bq,0);
 CTensorMath<type_t>::Fill(cTensor_V_Bq,0);
 CTensorMath<type_t>::Fill(cTensor_M_Bk,0);
 CTensorMath<type_t>::Fill(cTensor_V_Bk,0);
 CTensorMath<type_t>::Fill(cTensor_M_Bv,0);
 CTensorMath<type_t>::Fill(cTensor_V_Bv,0);

 //поправки к весам и сдвигам
 cTensor_dWq=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_dWk=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_dWv=CTensor<type_t>(1,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);

 cTensor_dWq_Batch=CTensor<type_t>(BatchSize,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_dWk_Batch=CTensor<type_t>(BatchSize,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);
 cTensor_dWv_Batch=CTensor<type_t>(BatchSize,1,NumberOfHead*HeadDimension,NumberOfHead*HeadDimension);

 cTensor_dBq=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_dBk=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);
 cTensor_dBv=CTensor<type_t>(1,1,1,NumberOfHead*HeadDimension);

 CTensorMath<type_t>::Fill(cTensor_dWq,0);
 CTensorMath<type_t>::Fill(cTensor_dWk,0);
 CTensorMath<type_t>::Fill(cTensor_dWv,0);

 CTensorMath<type_t>::Fill(cTensor_dBq,0);
 CTensorMath<type_t>::Fill(cTensor_dBk,0);
 CTensorMath<type_t>::Fill(cTensor_dBv,0);

 //вспомогательные тензоры

 cTensor_dQ=CTensor<type_t>(BatchSize,1,TSize,NumberOfHead*HeadDimension);
 cTensor_dK=CTensor<type_t>(BatchSize,1,TSize,NumberOfHead*HeadDimension);
 cTensor_dV=CTensor<type_t>(BatchSize,1,TSize,NumberOfHead*HeadDimension);
 cTensor_dQh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);
 cTensor_dKh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);
 cTensor_dVh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,HeadDimension);

 cTensor_dP=CTensor<type_t>(BatchSize,NumberOfHead,TSize,TSize);
 cTensor_dSh=CTensor<type_t>(BatchSize,NumberOfHead,TSize,TSize);

 cTensor_dX=CTensor<type_t>(BatchSize,1,TSize,NumberOfHead*HeadDimension);
 cTensor_dX2=CTensor<type_t>(BatchSize,1,TSize,NumberOfHead*HeadDimension);

 cTensor_Bq_Batch=CTensor<type_t>(BatchSize,1,1,NumberOfHead*HeadDimension);
 cTensor_Bk_Batch=CTensor<type_t>(BatchSize,1,1,NumberOfHead*HeadDimension);
 cTensor_Bv_Batch=CTensor<type_t>(BatchSize,1,1,NumberOfHead*HeadDimension);
 cTensor_dBq_Batch=CTensor<type_t>(BatchSize,1,1,NumberOfHead*HeadDimension);
 cTensor_dBk_Batch=CTensor<type_t>(BatchSize,1,1,NumberOfHead*HeadDimension);
 cTensor_dBv_Batch=CTensor<type_t>(BatchSize,1,1,NumberOfHead*HeadDimension);

 cTensor_Ones=CTensor<type_t>(BatchSize,1,TSize,1);

 //инициализация: bias — нули (как в GPT-2), моменты — нули, единицы — единицы
 CTensorMath<type_t>::Fill(cTensor_Bq,0);
 CTensorMath<type_t>::Fill(cTensor_Bk,0);
 CTensorMath<type_t>::Fill(cTensor_Bv,0);
 CTensorMath<type_t>::Fill(cTensor_Ones,1);

}
//----------------------------------------------------------------------------------------------------
/*!завершить процесс обучения
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::TrainingStop(void)
{
 //удаляем все вспомогательные тензоры
 cTensor_Delta=CTensor<type_t>(1,1,1,1);

 iNetLayer_SoftMaxInput->TrainingStop();
 iNetLayer_SoftMax->TrainingStop();
}
//----------------------------------------------------------------------------------------------------
/*!выполнить обратный проход по сети для обучения
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::TrainingBackward(bool create_delta_weight)
{
 //выход предыдущего слоя — тот же X, что использовался в прямом проходе
 CTensor<type_t>& cTensor_X=PrevLayerPtr->GetOutputTensor();
 CTensor<type_t> &prev_delta=PrevLayerPtr->GetDeltaTensor();// для некоторых слоёв (splitter) запрос тензора дельты меняет внутренний счётчик подключённых слоёв, поэтому можно сделать только один запрос

 //обратный коэффициент масштабирования: 1/sqrt(Dk) — тот же, что в Forward
 const type_t attention_scale=static_cast<type_t>(1.0/sqrt(static_cast<double>(HeadDimension)));
/*
 //1. Обратное merge-преобразование градиента выхода:
 //   dOh[w,h,t,k] = dH[w,0,t,h*Dk+k]
 for(uint32_t w=0;w<BatchSize;w++)
 {
  for(uint32_t z=0;z<NumberOfHead;z++)
  {
   for(uint32_t y=0;y<TSize;y++)
   {
    for(uint32_t x=0;x<HeadDimension;x++)
    {
     cTensor_dOh.SetElement(w,z,y,x,cTensor_Delta.GetElement(w,0,y,z*HeadDimension+x));
    }
   }
  }
 }


 //2. Oh = P @ Vh  →  dVh = P.T @ dOh;  dP = dOh @ Vh.T
 CTensorMath<type_t>::LeftTransposeMul(cTensor_dVh,iNetLayer_SoftMax->GetOutputTensor(),cTensor_dOh);
 CTensorMath<type_t>::RightTransposeMul(cTensor_dP,cTensor_dOh,cTensor_Vh);
*/
 CTensorAttention<type_t>::AttentionBackward_dV_dP(cTensor_dVh,cTensor_dP,cTensor_Vh,iNetLayer_SoftMax->GetOutputTensor(),cTensor_Delta,HeadDimension);



 //3. Обратный проход softmax: dS_scaled = Jacobian(dP)
 //   после этого градиент лежит в тензоре входного слоя softmax [Batch,h,T,T]

 iNetLayer_SoftMax->GetDeltaTensor()=cTensor_dP;
 iNetLayer_SoftMax->TrainingBackward(create_delta_weight);
 iNetLayer_SoftMaxInput->TrainingBackward(create_delta_weight);
 CTensor<type_t>& cTensor_dS=iNetLayer_SoftMaxInput->GetDeltaTensor();

 //4. Обратный масштаб: dSh = dS_scaled * (1/sqrt(Dk))
 CTensorMath<type_t>::Mul(cTensor_dSh,cTensor_dS,attention_scale);

 //5. Sh = Qh @ Kh.T  →  dQh = dSh @ Kh;  dKh = dSh.T @ Qh
 CTensorMath<type_t>::Mul(cTensor_dQh,cTensor_dSh,cTensor_Kh);
 CTensorMath<type_t>::LeftTransposeMul(cTensor_dKh,cTensor_dSh,cTensor_Qh);

/*
 //6. Обратное split-преобразование: dQ,dK,dV — зеркально прямому split-у
 for(uint32_t w=0;w<BatchSize;w++)
 {
  for(uint32_t z=0;z<NumberOfHead;z++)
  {
   for(uint32_t y=0;y<TSize;y++)
   {
    for(uint32_t x=0;x<HeadDimension;x++)
    {
     cTensor_dQ.SetElement(w,0,y,z*HeadDimension+x,cTensor_dQh.GetElement(w,z,y,x));
     cTensor_dK.SetElement(w,0,y,z*HeadDimension+x,cTensor_dKh.GetElement(w,z,y,x));
     cTensor_dV.SetElement(w,0,y,z*HeadDimension+x,cTensor_dVh.GetElement(w,z,y,x));
    }
   }
  }
 }
 */
 CTensorAttention<type_t>::AttentionBackward_dQ_dK_dV(cTensor_dQ,cTensor_dK,cTensor_dV,cTensor_dQh,cTensor_dKh,cTensor_dVh);

 //7. Градиенты весов и смещений
 if (create_delta_weight==true)
 {
  //7.1 dWq += Σ_батч X.T @ dQ: батчевое умножение даёт [Batch,1,D,D], затем сумма по W
  //    в аккумулятор dWq: dWq = 1*sum_W(dWq) + 1*sum_W(dWq_Batch)
  CTensorMath<type_t>::LeftTransposeMul(cTensor_dWq_Batch,cTensor_X,cTensor_dQ);
  CTensorSum<type_t>::AddSumW(cTensor_dWq,cTensor_dWq,cTensor_dWq_Batch);

  CTensorMath<type_t>::LeftTransposeMul(cTensor_dWk_Batch,cTensor_X,cTensor_dK);
  CTensorSum<type_t>::AddSumW(cTensor_dWk,cTensor_dWk,cTensor_dWk_Batch);

  CTensorMath<type_t>::LeftTransposeMul(cTensor_dWv_Batch,cTensor_X,cTensor_dV);
  CTensorSum<type_t>::AddSumW(cTensor_dWv,cTensor_dWv,cTensor_dWv_Batch);

  //7.2 градиенты смещений: dBq[x] = Σ_w Σ_t dQ[w,0,t,x], накопление в dBq
  CTensorMath<type_t>::LeftTransposeMul(cTensor_dBq_Batch,cTensor_Ones,cTensor_dQ);
  CTensorMath<type_t>::LeftTransposeMul(cTensor_dBk_Batch,cTensor_Ones,cTensor_dK);
  CTensorMath<type_t>::LeftTransposeMul(cTensor_dBv_Batch,cTensor_Ones,cTensor_dV);

  CTensorSum<type_t>::AddSumW(cTensor_dBq,cTensor_dBq,cTensor_dBq_Batch);
  CTensorSum<type_t>::AddSumW(cTensor_dBk,cTensor_dBk,cTensor_dBk_Batch);
  CTensorSum<type_t>::AddSumW(cTensor_dBv,cTensor_dBv,cTensor_dBv_Batch);
 }

 //8. Градиент входа: dX = dQ@Wq.T + dK@Wk.T + dV@Wv.T
 CTensorMath<type_t>::RightTransposeMul(cTensor_dX,cTensor_dQ,cTensor_Wq);
 CTensorMath<type_t>::RightTransposeMul(cTensor_dX2,cTensor_dK,cTensor_Wk);
 CTensorMath<type_t>::Add(prev_delta,cTensor_dX,cTensor_dX2);
 CTensorMath<type_t>::RightTransposeMul(cTensor_dX2,cTensor_dV,cTensor_Wv);
 CTensorMath<type_t>::Add(prev_delta,prev_delta,cTensor_dX2);
}
//----------------------------------------------------------------------------------------------------
/*!сбросить поправки к весам
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::TrainingResetDeltaWeight(void)
{
 CTensorMath<type_t>::Fill(cTensor_dWq,0);
 CTensorMath<type_t>::Fill(cTensor_dWk,0);
 CTensorMath<type_t>::Fill(cTensor_dWv,0);
 CTensorMath<type_t>::Fill(cTensor_dBq,0);
 CTensorMath<type_t>::Fill(cTensor_dBk,0);
 CTensorMath<type_t>::Fill(cTensor_dBv,0);

 iNetLayer_SoftMaxInput->TrainingResetDeltaWeight();
 iNetLayer_SoftMax->TrainingResetDeltaWeight();

}
//----------------------------------------------------------------------------------------------------
/*!выполнить обновления весов
\param[in] speed Скорость обучения
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::TrainingUpdateWeight(double speed,double iteration,double batch_scale)
{
 iNetLayer_SoftMaxInput->TrainingUpdateWeight(speed,iteration,batch_scale);
 iNetLayer_SoftMax->TrainingUpdateWeight(speed,iteration,batch_scale);

 if (INetLayer<type_t>::GetTrainingMode()==INetLayer<type_t>::TRAINING_MODE_ADAM)
 {
  CTensorAdam<type_t>::Adam(cTensor_Wq,cTensor_dWq,cTensor_M_Wq,cTensor_V_Wq,BatchSize,speed*batch_scale,Beta1,Beta2,Epsilon,iteration);
  CTensorAdam<type_t>::Adam(cTensor_Wk,cTensor_dWk,cTensor_M_Wk,cTensor_V_Wk,BatchSize,speed*batch_scale,Beta1,Beta2,Epsilon,iteration);
  CTensorAdam<type_t>::Adam(cTensor_Wv,cTensor_dWv,cTensor_M_Wv,cTensor_V_Wv,BatchSize,speed*batch_scale,Beta1,Beta2,Epsilon,iteration);

  //градиенты bias уже просуммированы по всему батчу, поэтому batch_size=1
  CTensorAdam<type_t>::Adam(cTensor_Bq,cTensor_dBq,cTensor_M_Bq,cTensor_V_Bq,1,speed*batch_scale,Beta1,Beta2,Epsilon,iteration);
  CTensorAdam<type_t>::Adam(cTensor_Bk,cTensor_dBk,cTensor_M_Bk,cTensor_V_Bk,1,speed*batch_scale,Beta1,Beta2,Epsilon,iteration);
  CTensorAdam<type_t>::Adam(cTensor_Bv,cTensor_dBv,cTensor_M_Bv,cTensor_V_Bv,1,speed*batch_scale,Beta1,Beta2,Epsilon,iteration);
 }

 if (INetLayer<type_t>::GetTrainingMode()==INetLayer<type_t>::TRAINING_MODE_GRADIENT)
 {
  speed/=static_cast<double>(BatchSize);

  CTensorMath<type_t>::Sub(cTensor_Wq,cTensor_Wq,cTensor_dWq,1,speed/batch_scale);
  CTensorMath<type_t>::Sub(cTensor_Bq,cTensor_Bq,cTensor_dBq,1,speed/batch_scale);

  CTensorMath<type_t>::Sub(cTensor_Wk,cTensor_Wk,cTensor_dWk,1,speed/batch_scale);
  CTensorMath<type_t>::Sub(cTensor_Bk,cTensor_Bk,cTensor_dBk,1,speed/batch_scale);

  CTensorMath<type_t>::Sub(cTensor_Wv,cTensor_Wv,cTensor_dWv,1,speed/batch_scale);
  CTensorMath<type_t>::Sub(cTensor_Bv,cTensor_Bv,cTensor_dBv,1,speed/batch_scale);
 }


 if (EMAEnabled==true)
 {
  CTensorMath<type_t>::Add(cTensor_Bq_EMA,cTensor_Bq_EMA,cTensor_Bq,EMA_K,1.0-EMA_K);
  CTensorMath<type_t>::Add(cTensor_Bk_EMA,cTensor_Bk_EMA,cTensor_Bk,EMA_K,1.0-EMA_K);
  CTensorMath<type_t>::Add(cTensor_Bv_EMA,cTensor_Bv_EMA,cTensor_Bv,EMA_K,1.0-EMA_K);

  CTensorMath<type_t>::Add(cTensor_Wq_EMA,cTensor_Wq_EMA,cTensor_Wq,EMA_K,1.0-EMA_K);
  CTensorMath<type_t>::Add(cTensor_Wk_EMA,cTensor_Wk_EMA,cTensor_Wk,EMA_K,1.0-EMA_K);
  CTensorMath<type_t>::Add(cTensor_Wv_EMA,cTensor_Wv_EMA,cTensor_Wv,EMA_K,1.0-EMA_K);
 }
}
//----------------------------------------------------------------------------------------------------
/*!получить ссылку на тензор дельты слоя
\return Ссылка на тензор дельты слоя
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
CTensor<type_t>& CNetLayerSelfAttention<type_t>::GetDeltaTensor(void)
{
 return(cTensor_Delta);
}
//----------------------------------------------------------------------------------------------------
/*!ограничить веса в диапазон
\param[in] min Минимальное значение веса
\param[in] max Максимальное значение веса
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::ClipWeight(type_t min,type_t max)
{
 iNetLayer_SoftMaxInput->ClipWeight(min,max);
 iNetLayer_SoftMax->ClipWeight(min,max);

 CTensorClip<type_t>::Clip(cTensor_Wq,min,max);
 CTensorClip<type_t>::Clip(cTensor_Bq,min,max);

 CTensorClip<type_t>::Clip(cTensor_Wk,min,max);
 CTensorClip<type_t>::Clip(cTensor_Bk,min,max);

 CTensorClip<type_t>::Clip(cTensor_Wv,min,max);
 CTensorClip<type_t>::Clip(cTensor_Bv,min,max);
}

//----------------------------------------------------------------------------------------------------
/*!задать временной шаг
\param[in] index Индекс элемента пакета
\param[in] time_step Временной шаг
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::SetTimeStep(uint32_t index,uint32_t time_step)
{
 iNetLayer_SoftMaxInput->SetTimeStep(index,time_step);
 iNetLayer_SoftMax->SetTimeStep(index,time_step);
}

//----------------------------------------------------------------------------------------------------
/*!вывести размерность входного тензора слоя
\param[in] name Название слоя
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::PrintInputTensorSize(const std::string &name)
{
 if (PrevLayerPtr!=NULL) PrevLayerPtr->GetOutputTensor().Print(name+" SelfAttention: input ",false);
}
//----------------------------------------------------------------------------------------------------
/*!вывести размерность выходного тензора слоя
\param[in] name Название слоя
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::PrintOutputTensorSize(const std::string &name)
{
 cTensor_H.RestoreSize();
 GetOutputTensor().Print(name+" SelfAttention: output",false);
}
//----------------------------------------------------------------------------------------------------
/*!<разрешить/запретить использование усреднённых весов
\param[in] state - разрешить запретить использование усреднённых весов
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::EnableEMA(bool state)
{
 EMAEnabled=state;
 if (state==true)
 {
  cTensor_Wq_EMA=cTensor_Wq;
  cTensor_Wk_EMA=cTensor_Wk;
  cTensor_Wv_EMA=cTensor_Wv;
  cTensor_Bq_EMA=cTensor_Bq;
  cTensor_Bk_EMA=cTensor_Bk;
  cTensor_Bv_EMA=cTensor_Bv;
 }
 else
 {
  cTensor_Wq_EMA=CTensor<type_t>(1,1,1,1);
  cTensor_Wk_EMA=CTensor<type_t>(1,1,1,1);
  cTensor_Wv_EMA=CTensor<type_t>(1,1,1,1);
  cTensor_Bq_EMA=CTensor<type_t>(1,1,1,1);
  cTensor_Bk_EMA=CTensor<type_t>(1,1,1,1);
  cTensor_Bv_EMA=CTensor<type_t>(1,1,1,1);
 }
 iNetLayer_SoftMaxInput->EnableEMA(state);
 iNetLayer_SoftMax->EnableEMA(state);
}
//----------------------------------------------------------------------------------------------------
/*!загрузить усреднённые веса
\param[in] iDataStream_Ptr Указатель на класс ввода-вывода
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::LoadEMAWeight(IDataStream *iDataStream_Ptr,bool check_size)
{
 cTensor_Wq_EMA.Load(iDataStream_Ptr,check_size);
 cTensor_Wk_EMA.Load(iDataStream_Ptr,check_size);
 cTensor_Wv_EMA.Load(iDataStream_Ptr,check_size);
 cTensor_Bq_EMA.Load(iDataStream_Ptr,check_size);
 cTensor_Bk_EMA.Load(iDataStream_Ptr,check_size);
 cTensor_Bv_EMA.Load(iDataStream_Ptr,check_size);

 iNetLayer_SoftMaxInput->LoadEMAWeight(iDataStream_Ptr,check_size);
 iNetLayer_SoftMax->LoadEMAWeight(iDataStream_Ptr,check_size);

 return(true);
}
//----------------------------------------------------------------------------------------------------
/*!сохранить усреднённые веса
\param[in] iDataStream_Ptr Указатель на класс ввода-вывода
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::SaveEMAWeight(IDataStream *iDataStream_Ptr)
{
 cTensor_Wq_EMA.Save(iDataStream_Ptr);
 cTensor_Wk_EMA.Save(iDataStream_Ptr);
 cTensor_Wv_EMA.Save(iDataStream_Ptr);
 cTensor_Bq_EMA.Save(iDataStream_Ptr);
 cTensor_Bk_EMA.Save(iDataStream_Ptr);
 cTensor_Bv_EMA.Save(iDataStream_Ptr);

 iNetLayer_SoftMaxInput->SaveEMAWeight(iDataStream_Ptr);
 iNetLayer_SoftMax->SaveEMAWeight(iDataStream_Ptr);
 return(true);
}

//----------------------------------------------------------------------------------------------------
/*!включить режим вывода
\param[in] state Состояние режима вывода
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CNetLayerSelfAttention<type_t>::SetInferenceMode(bool state)
{
 INetLayer<type_t>::SetInferenceMode(state);
 iNetLayer_SoftMaxInput->SetInferenceMode(state);
 iNetLayer_SoftMax->SetInferenceMode(state);
}

//----------------------------------------------------------------------------------------------------
/*!тест слоя
\return Успех операции
*/
//----------------------------------------------------------------------------------------------------
template<class type_t>
bool CNetLayerSelfAttention<type_t>::Test(void)
{
 int32_t lz=1;
 int32_t ly=2;
 int32_t lx=6;
 int32_t batch_size=2;
 int32_t head=lx/3;

 CNetLayerConvolutionInput<type_t> cNetLayerConvolutionInput(lz,ly,lx,batch_size);
 CNetLayerSelfAttention<type_t> cNetLayerSelfAttention(head,false,&cNetLayerConvolutionInput,batch_size);

 cNetLayerConvolutionInput.TrainingStart();
 cNetLayerSelfAttention.TrainingStart();

 //делаем инициализацию
 cNetLayerConvolutionInput.Reset();
 cNetLayerSelfAttention.Reset();
 //вход
 for(int32_t w=0;w<batch_size;w++)
 {
  for(int32_t z=0;z<lz;z++)
  {
   for(int32_t y=0;y<ly;y++)
   {
    for(int32_t x=0;x<lx;x++)
    {
     type_t value=x+y*lx+w+z*2;
     cNetLayerConvolutionInput.GetOutputTensor().SetElement(w,z,y,x,value);
    }
   }
  }
 }
 cNetLayerConvolutionInput.GetOutputTensor().Print("Attention Input",true);
 //веса матриц внимания
 for(int32_t y=0;y<cNetLayerSelfAttention.cTensor_Wq.GetSizeY();y++)
 {
  for(int32_t x=0;x<cNetLayerSelfAttention.cTensor_Wq.GetSizeX();x++)
  {
   type_t value;
   value=x+y;
   value*=0.005;
   cNetLayerSelfAttention.cTensor_Wq.SetElement(0,0,y,x,value);
   value=y-x;
   value*=0.005;
   cNetLayerSelfAttention.cTensor_Wk.SetElement(0,0,y,x,value);
   value=x-y;
   cNetLayerSelfAttention.cTensor_Wv.SetElement(0,0,y,x,value);
  }
 }
 cNetLayerSelfAttention.cTensor_Wq.Print("Wq",true);
 cNetLayerSelfAttention.cTensor_Wk.Print("Wk",true);
 cNetLayerSelfAttention.cTensor_Wv.Print("Wv",true);
 for(int32_t x=0;x<cNetLayerSelfAttention.cTensor_Bq.GetSizeX();x++)
 {
  type_t value;
  value=x;
  cNetLayerSelfAttention.cTensor_Bq.SetElement(0,0,0,x,value);
  value=-x;
  cNetLayerSelfAttention.cTensor_Bk.SetElement(0,0,0,x,value);
  value=2*x;
  cNetLayerSelfAttention.cTensor_Bv.SetElement(0,0,0,x,value);
 }
 cNetLayerSelfAttention.cTensor_Bq.Print("Bq",true);
 cNetLayerSelfAttention.cTensor_Bk.Print("Bk",true);
 cNetLayerSelfAttention.cTensor_Bv.Print("Bv",true);
 //делаем прямой проход по слою
 cNetLayerConvolutionInput.Forward();
 cNetLayerSelfAttention.Forward();
 cNetLayerSelfAttention.GetOutputTensor().Print("Attention output",true);
 /*
 без тензорных ядер:

 ***** Attention output *****
W:2 Z:1 Y:2 X:6
==========0==========
-----0-----
-109.052536 -70.431519 -31.810507 -2.451244 17.646267 37.743778
-114.436615 -73.661972 -32.887321 -3.102632 15.692104 34.486843
==========1==========
-----0-----
-124.973938 -79.984360 -34.994789 0.416294 26.248884 52.081470
-130.295837 -83.177498 -36.059166 -0.182148 24.453558 49.089264

*/
 //делаем обратный проход по слою
 CTensor<type_t> cTensor_Delta=cNetLayerSelfAttention.GetOutputTensor();
 for(int32_t w=0;w<cTensor_Delta.GetSizeW();w++)
 {
  for(int32_t z=0;z<cTensor_Delta.GetSizeZ();z++)
  {
   for(int32_t y=0;y<cTensor_Delta.GetSizeY();y++)
   {
    for(int32_t x=0;x<cTensor_Delta.GetSizeX();x++)
    {
     type_t value=w+x*3-y*2-6;
     cTensor_Delta.SetElement(w,z,y,x,value);
    }
   }
  }
 }
 cTensor_Delta.Print("Delta",true);
 cNetLayerSelfAttention.GetDeltaTensor()=cTensor_Delta;

 cNetLayerConvolutionInput.TrainingResetDeltaWeight();
 cNetLayerSelfAttention.TrainingResetDeltaWeight();
 cNetLayerSelfAttention.TrainingBackward();
 cNetLayerConvolutionInput.TrainingBackward();

 cNetLayerSelfAttention.cTensor_dWq_Batch.Print("dWq_Batch",true);
 cNetLayerSelfAttention.cTensor_dWk_Batch.Print("dWk_Batch",true);
 cNetLayerSelfAttention.cTensor_dWv_Batch.Print("dWv_Batch",true);

 cNetLayerSelfAttention.cTensor_dBq_Batch.Print("dBq_Batch",true);
 cNetLayerSelfAttention.cTensor_dBk_Batch.Print("dBk_Batch",true);
 cNetLayerSelfAttention.cTensor_dBv_Batch.Print("dBv_Batch",true);

 cNetLayerSelfAttention.cTensor_dWq.Print("dWq",true);
 cNetLayerSelfAttention.cTensor_dWk.Print("dWk",true);
 cNetLayerSelfAttention.cTensor_dWv.Print("dWv",true);

 cNetLayerSelfAttention.cTensor_dBq.Print("dBq",true);
 cNetLayerSelfAttention.cTensor_dBk.Print("dBk",true);
 cNetLayerSelfAttention.cTensor_dBv.Print("dBv",true);

 cNetLayerSelfAttention.cTensor_dQh.Print("dQh",true);
 cNetLayerSelfAttention.cTensor_dKh.Print("dKh",true);
 cNetLayerSelfAttention.cTensor_dVh.Print("dVh",true);

 cNetLayerSelfAttention.cTensor_dQ.Print("dQ",true);
 cNetLayerSelfAttention.cTensor_dK.Print("dK",true);
 cNetLayerSelfAttention.cTensor_dV.Print("dV",true);

 cNetLayerConvolutionInput.GetDeltaTensor().Print("Delta входа",true);

 return(true);
}
#endif
