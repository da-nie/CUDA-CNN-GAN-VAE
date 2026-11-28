#ifndef C_MODEL_BASIC_DIFFUSION_H
#define C_MODEL_BASIC_DIFFUSION_H

//****************************************************************************************************
//Класс-основа для сетей Diffusion
//****************************************************************************************************

//****************************************************************************************************
//подключаемые библиотеки
//****************************************************************************************************

#include <string>
#include <vector>
#include <array>
#include <memory>
#include <math.h>
#include <random>

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include "../../system/system.h"
#include "../../common/tga.h"
#include "../../common/ccolormodel.h"
#include "../ctimestamp.cu.h"

#include "cmodelmain.cu.h"

//****************************************************************************************************
//Класс-основа для сетей VAE
//****************************************************************************************************
template<class type_t>
class CModelBasicDiffusion:public CModelMain<type_t>
{
 public:
  //-перечисления---------------------------------------------------------------------------------------
  //-структуры------------------------------------------------------------------------------------------
  //-константы------------------------------------------------------------------------------------------
 protected:
  //-структуры------------------------------------------------------------------------------------------
  //параметры диффузии
  struct SDiffusion
  {
   std::vector<type_t> Beta;///<параметры шума для каждого шага
   std::vector<type_t> Alpha;///<1-beta
   std::vector<type_t> AlphaBar;///<произведение alpha от 0 до t

   void Init(uint32_t time_counter)///<инициализация
   {
    Beta.resize(time_counter);
    Alpha.resize(time_counter);
    AlphaBar.resize(time_counter);
    //заполняем коэффициенты зашумления
   /*
    float beta_start=0.01f;
    float beta_end=0.3f;
    for(uint32_t i=0;i<time_counter;i++)
    {
     Beta[i]=beta_start+(beta_end-beta_start)*i/(time_counter-1);
     Alpha[i]=1-Beta[i];
     if (i==0) AlphaBar[i]=Alpha[i];
          else AlphaBar[i]=AlphaBar[i-1]*Alpha[i];
    }*/

    const float s=0.008f;
    const float PI=3.141592653589793f;

    //вычисляем AlphaBar[t] для t от 0 до time_counter-1
    for(uint32_t t=0;t<time_counter;t++)
    {
     float k=static_cast<float>(t)/static_cast<float>(time_counter);
     float value=cosf((k+s)/(1.0f+s)*PI*0.5f);
     AlphaBar[t]=value*value;
    }
    //нормировка (AlphaBar[0] станет строго 1.0)
    float alpha_0=AlphaBar[0];
    for(uint32_t t=0;t<time_counter;t++) AlphaBar[t]/=alpha_0;
    //вычисляем Alpha[t] и Beta[t]
    for(uint32_t t=0;t<time_counter;t++)
    {
     float prev_alpha_bar=(t==0)?1.0f:AlphaBar[t-1];
     if (AlphaBar[t]>1.0f) AlphaBar[t]=1.0f;
     Alpha[t]=AlphaBar[t]/prev_alpha_bar;
     Beta[t]=1.0f-Alpha[t];
    }
   }
  };

  //параметры обучающих изображений
  struct STrainingImage
  {
   uint32_t RealImageIndex;///<индекс истинного изображения
   typename CModelMain<type_t>::SImageTransformation sImageTransformation;///<преобразование изображения
  };
  //-переменные-----------------------------------------------------------------------------------------
  uint32_t IMAGE_WIDTH;///<ширина входных изображений
  uint32_t IMAGE_HEIGHT;///<высота входных изображений
  uint32_t IMAGE_DEPTH;///<глубина входных изображений

  uint32_t BATCH_AMOUNT;///<количество пакетов
  uint32_t BATCH_SIZE;///<размер пакета

  uint32_t ITERATION_OF_SAVE_IMAGE;///<какую итерацию сохранять изображения
  uint32_t ITERATION_OF_SAVE_NET;///<какую итерацию сохранять сеть

  uint32_t TIME_COUNTER;///<число шагов по времени для получения изображения

  double SPEED;///<скорость обучения

  std::vector<std::shared_ptr<INetLayer<type_t> > > DiffusionNet;///<сеть кодера-декодера

  CTensor<type_t> cTensor_Image;
  CTensor<type_t> cTensor_ImageSource;
  CTensor<type_t> cTensor_NoisyImage;
  CTensor<type_t> cTensor_Error;
  CTensor<type_t> cTensor_Noise;
  CTensor<type_t> cTensor_SqrtAlphaBar;
  CTensor<type_t> cTensor_OneMinusAlphaBar;

  std::vector< std::vector<type_t> > RealImage;///<образы истинных изображений
  std::vector<uint32_t> TrainingImageIndex;///<индексы изображений в обучающем наборе
  std::vector<STrainingImage> TrainingImage;///<изображения в обучающем наборе

  using CModelMain<type_t>::STRING_BUFFER_SIZE;

  using CModelMain<type_t>::SafeLog;
  using CModelMain<type_t>::CrossEntropy;
  using CModelMain<type_t>::IsExit;
  using CModelMain<type_t>::SetExitState;
  using CModelMain<type_t>::LoadMNISTImage;
  using CModelMain<type_t>::LoadImage;
  using CModelMain<type_t>::SaveNetLayers;
  using CModelMain<type_t>::LoadNetLayers;
  using CModelMain<type_t>::SaveNetLayersEMA;
  using CModelMain<type_t>::LoadNetLayersEMA;
  using CModelMain<type_t>::SaveNetLayersTrainingParam;
  using CModelMain<type_t>::LoadNetLayersTrainingParam;
  using CModelMain<type_t>::ExchangeImageIndex;
  using CModelMain<type_t>::SaveImage;
  using CModelMain<type_t>::SpeedTest;
  using CModelMain<type_t>::TransformationImage;

  uint32_t Iteration;///<итерация

  SDiffusion sDiffusion;///<параметры диффузии
  std::vector<type_t> NoisyImage;///<зашумлённое изображение
  std::vector<type_t> Noise;///<накладываемый шум

  double ChannelMean[3];
  double ChannelSigma[3];

  bool UseMinSNRWeight;///<флаг для A/B-сравнения
 public:
  //-конструктор----------------------------------------------------------------------------------------
  CModelBasicDiffusion(void);
  //-деструктор-----------------------------------------------------------------------------------------
  ~CModelBasicDiffusion();
 public:
  //-открытые функции-----------------------------------------------------------------------------------
  void Execute(void);///<выполнить
 protected:
  //-закрытые функции-----------------------------------------------------------------------------------
  virtual void CreateDiffusionNet(void)=0;///<создать сеть
  void LoadNet(void);///<загрузить сети
  void SaveNet(void);///<сохранить сети
  void LoadTrainingParam(void);///<загрузить параметры обучения
  void SaveTrainingParam(void);///<сохранить параметры обучения
  void TrainingDiffusionNet(uint32_t mini_batch_index,double &cost);///<обучение диффузионной сети
  void SaveRandomImageDDIM(int32_t step_counter);///<сохранить изображение с сокращённым проходом по шагам
  void SaveRandomImageDDPM(void);///<сохранить изображение с полным проходом по всем шагам
  void SaveKitImage(void);///<сохранить изображение из набора
  void Training(void);///<обучение нейросети
  virtual void TrainingNet(bool mnist);///<запуск обучения нейросети

  void InitDiffusion(void);///<инициализация параметров диффузии
  void SetNoisyImage(CTensor<type_t> &cTensor_NoisyImage,CTensor<type_t> &cTensor_Noise,const CTensor<type_t> &cTensor_Image,const std::vector<uint32_t> &time_step_array);///<заполнить тензор зашумлённым изображением
  void GetNoiseTensor(CTensor<type_t> &cTensor);///<получить тензор шума

  void DebugVarVsTime(void);///<диагностика: Var(eps_theta) как функция от t
  void DebugVarVsTimeForImage(void);///<диагностика: Var(eps_theta) как функция от t для изображений

  void TestX0Restoration(CTensor<type_t> &real_image,const std::vector<int32_t> &t_list);///<тест восстановления x0
  void TestX0Restoration2(CTensor<type_t> &real_image,const std::vector<int32_t> &t_list);///<тест восстановления x0 + диагностика шумового бюджета
  type_t GetMinSNRWeight(uint32_t time_step,type_t gamma);
};

//----------------------------------------------------------------------------------------------------
//конструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CModelBasicDiffusion<type_t>::CModelBasicDiffusion(void)
{
 BATCH_AMOUNT=0;
 BATCH_SIZE=0;

 IMAGE_WIDTH=0;
 IMAGE_HEIGHT=0;
 IMAGE_DEPTH=0;

 SPEED=0;

 BATCH_SIZE=1;

 ITERATION_OF_SAVE_IMAGE=1;
 ITERATION_OF_SAVE_NET=1;

 Iteration=0;

 TIME_COUNTER=500;

 UseMinSNRWeight=true;
}
//----------------------------------------------------------------------------------------------------
//деструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CModelBasicDiffusion<type_t>::~CModelBasicDiffusion()
{
}
//****************************************************************************************************
//закрытые функции
//****************************************************************************************************
//----------------------------------------------------------------------------------------------------
//загрузить сети
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::LoadNet(void)
{
 FILE *file=fopen("diffusion_neuronet.net","rb");
 if (file!=NULL)
 {
  fclose(file);
  std::unique_ptr<IDataStream> iDataStream_Disc_Ptr(IDataStream::CreateNewDataStreamFile("diffusion_neuronet.net",false));
  LoadNetLayers(iDataStream_Disc_Ptr.get(),DiffusionNet);
  SYSTEM::PutMessageToConsole("Сеть диффузионной модели загружена.");
 }
 file=fopen("diffusion_neuronet_ema.net","rb");
 if (file!=NULL)
 {
  fclose(file);
  std::unique_ptr<IDataStream> iDataStream_Disc_Ptr(IDataStream::CreateNewDataStreamFile("diffusion_neuronet_ema.net",false));
  LoadNetLayersEMA(iDataStream_Disc_Ptr.get(),DiffusionNet);
  SYSTEM::PutMessageToConsole("Сеть диффузионной модели со средними коэффициентами загружена.");
 }

}

//----------------------------------------------------------------------------------------------------
//сохранить сети
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SaveNet(void)
{
 std::unique_ptr<IDataStream> iDataStream_Disc_Ptr(IDataStream::CreateNewDataStreamFile("diffusion_neuronet.net",true));
 SaveNetLayers(iDataStream_Disc_Ptr.get(),DiffusionNet);
 std::unique_ptr<IDataStream> iDataStream_Disc_EMA_Ptr(IDataStream::CreateNewDataStreamFile("diffusion_neuronet_ema.net",true));
 SaveNetLayersEMA(iDataStream_Disc_EMA_Ptr.get(),DiffusionNet);
}
//----------------------------------------------------------------------------------------------------
//загрузить параметры обучения
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::LoadTrainingParam(void)
{
 FILE *file=fopen("diffusion_training_param.net","rb");
 if (file!=NULL)
 {
  fclose(file);
  std::unique_ptr<IDataStream> iDataStream_Disc_Ptr(IDataStream::CreateNewDataStreamFile("diffusion_training_param.net",false));
  LoadNetLayersTrainingParam(iDataStream_Disc_Ptr.get(),DiffusionNet,Iteration);
  SYSTEM::PutMessageToConsole("Параметры обучения диффузионной сети загружены.");
 }
}
//----------------------------------------------------------------------------------------------------
//сохранить параметры обучения
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SaveTrainingParam(void)
{
 std::unique_ptr<IDataStream> iDataStream_Disc_Ptr(IDataStream::CreateNewDataStreamFile("diffusion_training_param.net",true));
 SaveNetLayersTrainingParam(iDataStream_Disc_Ptr.get(),DiffusionNet,Iteration);
}

//----------------------------------------------------------------------------------------------------
//обучение диффузионной сети
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::TrainingDiffusionNet(uint32_t mini_batch_index,double &cost)
{
 char str[STRING_BUFFER_SIZE];
 static std::vector<uint32_t> time_step_array(BATCH_SIZE);

 static std::vector<typename CModelMain<type_t>::SImageTransformation> sImageTransformation_List(BATCH_SIZE);//список преобразования изображений

 //создаём тензор входных изображений
 for(uint32_t b=0;b<BATCH_SIZE;b++)
 {
  if (IsExit()==true) throw("Стоп");
  uint32_t img=b+mini_batch_index*BATCH_SIZE;
  uint32_t training_index=TrainingImageIndex[img];
  uint32_t real_index=TrainingImage[training_index].RealImageIndex;
  uint32_t time_step=CRandom<float>::GetRandValue(TIME_COUNTER*10);
  time_step%=TIME_COUNTER;

  //задаём массив времени
  time_step_array[b]=time_step;
  //задаём тензор изображения
  type_t *ptr=&RealImage[real_index][0];
  uint32_t size=RealImage[real_index].size();
  cTensor_ImageSource.CopyItemLayerWToDevice(b,ptr,size);
  sImageTransformation_List[b]=TrainingImage[training_index].sImageTransformation;
  //задаём временную метку
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->SetTimeStep(b,time_step);
 }
 //преобразуем изображения в зависимости от настроек
 TransformationImage(cTensor_Image,cTensor_ImageSource,sImageTransformation_List);

/*
 //тест обучения
 std::vector<int32_t> tl={1,10,30,50,100,150,250,350,450};
 TestX0Restoration(cTensor_Image,tl);
 throw("Стоп");
 */

 /*
 //тест восстановления + диагностика шумового бюджета
 std::vector<int32_t> tl={1,2,4,8,16,24,32,48,64,96,128,192,256,320,384,448,499};
 TestX0Restoration2(cTensor_Image,tl);
 throw("Стоп");
 */


 //накладываем шум на изображение
 //изображение с шумом, шум, изображение,массив времени
 SetNoisyImage(DiffusionNet[0]->GetOutputTensor(),cTensor_Noise,cTensor_Image,time_step_array);
/*
 for(uint32_t b=0;b<BATCH_SIZE;b++)
 {
  if (IsExit()==true) throw("Стоп");
  //задаём изображение
  {
   CTimeStamp cTimeStamp("Задание изображения:");
   //вход сети подключён к изображению с шумом
   uint32_t img=b+mini_batch_index*BATCH_SIZE;
   uint32_t training_index=TrainingImageIndex[img];
   uint32_t real_index=TrainingImage[training_index].RealImageIndex;
   uint32_t time_step=TrainingImage[training_index].TimeStep;
   //задаём изображение с шумом
   SetNoisyImage(b,time_step,DiffusionNet[0]->GetOutputTensor(),cTensor_Image,cTensor_Noise,RealImage[real_index]);
   //задаём временную метку
   for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->SetTimeStep(b,time_step);
  }
 }
*/


 //вычисляем сеть
 {
  CTimeStamp cTimeStamp("Вычисление сети:");
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->Forward();
 }
 {
  CTimeStamp cTimeStamp("Вычисление ошибки:");
  CTensorMath<type_t>::Sub(cTensor_Error,DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor(),cTensor_Noise,2,2);
 }
 {
  CTimeStamp cTimeStamp("Задание ошибки:");
  DiffusionNet[DiffusionNet.size()-1]->GetDeltaTensor()=cTensor_Error;
 }
 //считаем ошибку
 CTensorMath<type_t>::Pow2(cTensor_Error,cTensor_Error,static_cast<type_t>(1.0/4.0));
 static CTensor<type_t> cTensor_Loss(cTensor_Error.GetSizeW(),cTensor_Error.GetSizeZ(),1,1);
 CTensorSum<type_t>::SumXY(cTensor_Loss,cTensor_Error);

 double error=0;
 for(uint32_t b=0;b<BATCH_SIZE;b++)
 {
  for(uint32_t z=0;z<cTensor_Error.GetSizeZ();z++)
  {
   error+=cTensor_Loss.GetElement(b,z,0,0);
  }
 }
 error/=static_cast<double>(BATCH_SIZE);
 cost+=error;


 error/=static_cast<double>(BATCH_SIZE);
 cost+=error;

 ////////////////////////////////////////////////////////////////////////////////
 // НОВОЕ: min-SNR-взвешивание дельты сети (2δ → 2·w·δ)
 ////////////////////////////////////////////////////////////////////////////////
 if (UseMinSNRWeight==true)
 {
  CTimeStamp cTimeStamp("min-SNR взвешивание:");
  //тензор весов: каждому образцу батча — свой вес по его time_step
  static CTensor<type_t> cTensor_Weight(cTensor_Error.GetSizeW(),cTensor_Error.GetSizeZ(),cTensor_Error.GetSizeY(),cTensor_Error.GetSizeX());
  static std::vector<type_t> snr_weight_buffer;
  const uint32_t item_size=cTensor_Weight.GetSizeZ()*cTensor_Weight.GetSizeY()*cTensor_Weight.GetSizeX();
  snr_weight_buffer.resize(item_size);
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   type_t weight=GetMinSNRWeight(time_step_array[b],static_cast<type_t>(5.0));//gamma=5
   for(uint32_t i=0;i<item_size;i++) snr_weight_buffer[i]=weight;
   cTensor_Weight.CopyItemLayerWToDevice(b,&snr_weight_buffer[0],item_size);
  }
  //поэлементно умножаем дельту последнего слоя на веса
  CTensor<type_t> &cTensor_Delta=DiffusionNet[DiffusionNet.size()-1]->GetDeltaTensor();
  CTensorMath<type_t>::TensorItemProduction(cTensor_Delta,cTensor_Delta,cTensor_Weight);
 }
 //выполняем вычисление весов
 {
  CTimeStamp cTimeStamp("Обучение сети:");
  for(uint32_t m=0,n=DiffusionNet.size()-1;m<DiffusionNet.size();m++,n--) DiffusionNet[n]->TrainingBackward();
 }
}

//----------------------------------------------------------------------------------------------------
// Сэмплер DDIM v7 = v6 (проекция + cap x̂0 + annealed η + HF-компенсация + x̂0-полиш)
//                     + polish при ФИКСИРОВАННОМ t + early-stop.
//
// Что показал прогон v6: polish снизил HF финала 0.1522→0.0867 (шум 9%→3.5% var),
// но сошёлся к полу: факторы шага n²_{k+1}/n²_k росли 0.65→0.73→…→1.03. Причина:
// polish снижал conditioning t (60→11), а эхо модели на маленьких t падает
// (a: 0.67@t=60 → 0.4@t=16 → 0.08@t=2 из TestX0Restoration2) — фактор шага
// (1−a)²+Var_h поднимается к 1, удаление перестаёт выигрывать у галлюцинации,
// при t≤18 шум даже слегка растёт (0.0831→0.0867).
//
// НОВОЕ в v7:
//  1) Polish при ФИКСИРОВАННОМ t=POLISH_T=100. Вход polish — состояние с n²≈0.114,
//     sched(100)≈0.107 — состояние выглядит для модели «по расписанию», его эхо
//     максимально (a≈0.78, Var_h≈0.17 → фактор шага ≈0.22). Каждый шаг x̂0-итерации
//     умножает шум на ~0.2-0.5: 0.114 → 0.025 → 0.006 → пол ~0.004.
//  2) Early-stop: как только n²<0.012 (HF≈0.067), итерации останавливаются —
//     ниже всё равно не выжать (внесение галлюцинации √n²·h' сравняется с удалением).
//
// Ожидаемый финал: HF ≈ 0.060-0.066 при цели HF_SIG=0.0575 (остаточный шум ~0.5-1% var).
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SaveRandomImageDDIM(int32_t step_counter)
{
	// ---- константы режима ----
	static const type_t ETA_MAX      = (type_t)0.35f;
	static const type_t ETA_RAMP_T   = (type_t)0.4f;    // доля от TIME_COUNTER
	static const type_t VAR_FIX      = (type_t)1.0f;
	static const type_t MEAN_FIX     = (type_t)1.0f;
	static const type_t X0_AMP_CAP   = (type_t)30.0f;
	static const double HF_SIG       = 0.0575;          // HF реальных картинок (TestX0Restoration2)
	static const double HF_NOISE     = 0.889;           // HF белого шума N(0,1)
	static const int32_t POLISH_T    = 100;             // фиксированный conditioning polish
	static const int32_t POLISH_STEP = 10;              // итераций x̂0-полиша
	static const double POLISH_N2_MIN = 0.012;          // early-stop: HF≈0.067

	// ---- вспом: mean/var/HF (box3×3 high-pass) ----
	auto StatsHF = [&](CTensor<type_t>& x, double& mean, double& var, double& hf)
	{
		double s = 0, s2 = 0, hs = 0, hs2 = 0;
		uint64_t cnt = 0;
		for (uint32_t b = 0; b < BATCH_SIZE; b++)
			for (uint32_t z = 0; z < x.GetSizeZ(); z++)
				for (uint32_t y = 0; y < x.GetSizeY(); y++)
					for (uint32_t u = 0; u < x.GetSizeX(); u++)
					{
						double v = x.GetElement(b, z, y, u);
						s += v; s2 += v * v;
						double acc = 0;
						for (int32_t dy = -1; dy <= 1; dy++)
							for (int32_t du = -1; du <= 1; du++)
							{
								int32_t yy = (int32_t)y + dy; if (yy < 0) yy = 0;
								if (yy >= (int32_t)x.GetSizeY()) yy = (int32_t)x.GetSizeY() - 1;
								int32_t uu = (int32_t)u + du; if (uu < 0) uu = 0;
								if (uu >= (int32_t)x.GetSizeX()) uu = (int32_t)x.GetSizeX() - 1;
								acc += x.GetElement(b, z, (uint32_t)yy, (uint32_t)uu);
							}
						double hp = v - acc / 9.0;
						hs += hp; hs2 += hp * hp;
						cnt++;
					}
		mean = s / cnt;
		var = s2 / cnt - mean * mean;
		double hm = hs / cnt;
		double hvar = hs2 / cnt - hm * hm;
		hf = (var > 1e-12) ? hvar / var : 0.0;
	};

	// ---- вспом: проекция per channel ----
	auto Project = [&](CTensor<type_t>& x, type_t target_mean, type_t target_std)
	{
		for (uint32_t z = 0; z < x.GetSizeZ(); z++)
		{
			double s = 0, s2 = 0;
			uint64_t cnt = 0;
			for (uint32_t b = 0; b < BATCH_SIZE; b++)
				for (uint32_t y = 0; y < x.GetSizeY(); y++)
					for (uint32_t u = 0; u < x.GetSizeX(); u++)
					{
						double v = x.GetElement(b, z, y, u);
						s += v; s2 += v * v; cnt++;
					}
			double m = s / cnt;
			double sd = std::sqrt(std::max(s2 / cnt - m * m, 1e-12));
			type_t k = (type_t)1.0f + VAR_FIX * ((type_t)(target_std / sd) - (type_t)1.0f);
			type_t m_new = (type_t)m + MEAN_FIX * (target_mean - (type_t)m);
			for (uint32_t b = 0; b < BATCH_SIZE; b++)
				for (uint32_t y = 0; y < x.GetSizeY(); y++)
					for (uint32_t u = 0; u < x.GetSizeX(); u++)
					{
						type_t v = x.GetElement(b, z, y, u);
						x.SetElement(b, z, y, u, (v - (type_t)m) * k + m_new);
					}
		}
	};

	// ---- вспом: один проход ----
	// add_noise : стартовать с чистого шума (true) или взять текущее состояние как x_t (false, polish)
	// use_proj  : проекция на маргинал после каждого шага (только основная траектория)
	// compensate: HF-компенсация шумового бюджета
	// x0_direct : state := x̂0 каждый шаг, без ре-инъекции ε̂-шума (режим polish)
	// fixed_t   : не снижать t между итерациями (polish держит лучший conditioning)
	auto RunDDIM = [&](int32_t t_start, int32_t n_steps, bool add_noise, bool use_proj, bool compensate, bool x0_direct, bool fixed_t, const char* tag)
	{
		if (add_noise) GetNoiseTensor(DiffusionNet[0]->GetOutputTensor());

		int32_t step = std::max(1, t_start / std::max(1, n_steps));
		int32_t t = t_start;
		for (int32_t n = 0; n < n_steps; n++)
		{
			if (t < 1) t = 1;

			for (uint32_t b = 0; b < BATCH_SIZE; b++)
				for (uint32_t layer = 0; layer < DiffusionNet.size(); layer++)
					DiffusionNet[layer]->SetTimeStep(b, t);

			for (uint32_t layer = 0; layer < DiffusionNet.size(); layer++) DiffusionNet[layer]->Forward();

			CTensor<type_t>& input_noise  = DiffusionNet[0]->GetOutputTensor();
			CTensor<type_t>& output_noise = DiffusionNet[DiffusionNet.size() - 1]->GetOutputTensor();

			int32_t t_prev = (fixed_t) ? t : ((n == n_steps - 1) ? 0 : std::max(0, t - step));

			type_t alpha_bar_t    = sDiffusion.AlphaBar[t];
			type_t alpha_bar_prev = sDiffusion.AlphaBar[t_prev];
			type_t sqrt_ab_t        = std::sqrt(std::max((type_t)1e-20f, alpha_bar_t));
			type_t sqrt_ab_prev     = std::sqrt(alpha_bar_prev);
			type_t sqrt_one_minus_t = std::sqrt(std::max((type_t)0.0f, (type_t)1.0f - alpha_bar_t));

			// ---- компенсация шумового бюджета по HF ----
			type_t eps_scale = (type_t)1.0f;
			if (compensate)
			{
				double m, v, hf;
				StatsHF(input_noise, m, v, hf);
				double n2 = (hf - HF_SIG) / (HF_NOISE - HF_SIG);   // фактический шум var по HF
				double sched = (double)(1.0f - alpha_bar_t);       // плановый шум var
				if (n2 < 0.0) n2 = 0.0;
				if (n2 > 1.0) n2 = 1.0;
				if (!x0_direct && n2 < sched) n2 = sched;          // на траектории не опускаемся ниже плана;
				                                                   // в polish удаляем фактический
				eps_scale = (type_t)std::sqrt(n2 / std::max(sched, 1e-9));
				printf("   noise-budget %s t=%d: HF=%.4f -> n2=%.4f (sched %.4f) eps_scale=%.3f\n",
				       tag, t, hf, n2, sched, (double)eps_scale);
				if (x0_direct && n2 < POLISH_N2_MIN)               // цель достигнута — дальше не выжать
				{
					printf("   polish early-stop: n2=%.4f < %.4f\n", n2, POLISH_N2_MIN);
					break;
				}
			}

			// annealed η (только основная траектория; polish η=0 и без ре-инъекции)
			type_t eta = (type_t)0.0f;
			if (use_proj)
			{
				type_t ramp = (type_t)t / ((type_t)TIME_COUNTER * ETA_RAMP_T);
				if (ramp > 1.0f) ramp = 1.0f;
				eta = ETA_MAX * ramp;
			}

			type_t sigma2 = 0.0f;
			if (eta > 0.0f && t_prev > 0)
				sigma2 = eta * eta * ((1.0f - alpha_bar_prev) / (1.0f - alpha_bar_t)) * (1.0f - alpha_bar_t / alpha_bar_prev);
			type_t sqrt_dir = std::sqrt(std::max((type_t)0.0f, (type_t)1.0f - alpha_bar_prev - sigma2));
			type_t sqrt_sig = std::sqrt(sigma2);

			if (sigma2 > 0.0f) GetNoiseTensor(cTensor_Noise);

			type_t x0_denom = std::max(sqrt_ab_t, sqrt_one_minus_t / X0_AMP_CAP);

			for (uint32_t b = 0; b < BATCH_SIZE; b++)
				for (uint32_t z = 0; z < input_noise.GetSizeZ(); z++)
					for (uint32_t y = 0; y < input_noise.GetSizeY(); y++)
						for (uint32_t x = 0; x < input_noise.GetSizeX(); x++)
						{
							type_t input  = input_noise.GetElement(b, z, y, x);
							type_t output = output_noise.GetElement(b, z, y, x) * eps_scale;  // компенсация

							type_t x0_pred = (input - sqrt_one_minus_t * output) / x0_denom;
							if (!std::isfinite(x0_pred)) x0_pred = (type_t)0.0f;

							type_t prev;
							if (x0_direct)
							{
								prev = x0_pred;   // polish: состояние := x̂0, шум не возвращаем
							}
							else
							{
								prev = sqrt_ab_prev * x0_pred + sqrt_dir * output;
								if (sigma2 > 0.0f) prev += sqrt_sig * cTensor_Noise.GetElement(b, z, y, x);
							}
							if (!std::isfinite(prev)) prev = (type_t)0.0f;

							input_noise.SetElement(b, z, y, x, prev);
						}

			if (use_proj)
				Project(DiffusionNet[0]->GetOutputTensor(), (type_t)0.0f, (type_t)1.0f);

			// диагностика
			{
				double m, v, h;
				StatsHF(DiffusionNet[0]->GetOutputTensor(), m, v, h);
				printf("%s t=%d  mean=%+.3f  var=%.3f  HF=%.4f\n", tag, t, m, v, h);

				char str[256];
				sprintf(str, "Test/DDIM/ddim%s_t%03d.tga", tag, t);
				SaveImage(DiffusionNet[0]->GetOutputTensor(), str, 0, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH);
			}

			if (!fixed_t) t -= step;   // в polish t фиксирован
		}
	};

	SYSTEM::MakeDirectory("Test/DDIM");

	for (uint32_t layer = 0; layer < DiffusionNet.size(); layer++)
	{
		DiffusionNet[layer]->SetUseEMA(true);
		DiffusionNet[layer]->SetInferenceMode(true);
	}

	// ---- 1. Основная траектория: T-1 → 0, annealed η, проекция ON, компенсация ON ----
	RunDDIM(TIME_COUNTER - 1, step_counter, true, true, true, false, false, "");

	// ---- 2. POLISH: x̂0-итерация при фиксированном t=100, компенсация ON, early-stop ----
	{
		double m0, v0, h0, m1, v1, h1;
		StatsHF(DiffusionNet[0]->GetOutputTensor(), m0, v0, h0);
		printf("POLISH start: var=%.4f HF=%.4f (t fixed at %d)\n", v0, h0, POLISH_T);

		RunDDIM(POLISH_T, POLISH_STEP, false, false, true, true, true, "-polish");

		StatsHF(DiffusionNet[0]->GetOutputTensor(), m1, v1, h1);
		printf("POLISH done:  var=%.4f HF=%.4f  (target HF=%.4f) -> renorm to 1\n", v1, h1, HF_SIG);
		Project(DiffusionNet[0]->GetOutputTensor(), (type_t)0.0f, (type_t)1.0f);
	}

	// ---- 3. Финальное изображение (выход из нормализованного пространства) ----
	cTensor_Image = DiffusionNet[0]->GetOutputTensor();
	char str[STRING_BUFFER_SIZE];
	static uint32_t counter = 0;
	for (uint32_t n = 0; n < BATCH_SIZE; n++)
	{
		sprintf(str, "Test/test%05i-%03i.tga", (int)counter, (int)n);

		for (size_t c = 0; c < IMAGE_DEPTH; c++)
			for (size_t y = 0; y < IMAGE_HEIGHT; y++)
				for (size_t x = 0; x < IMAGE_WIDTH; x++)
				{
					type_t v = cTensor_Image.GetElement(n, c, y, x);
					v = v * ChannelSigma[c] + ChannelMean[c];
					cTensor_Image.SetElement(n, c, y, x, v);
				}

		SaveImage(cTensor_Image, str, n, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH);
		if (n == 0) SaveImage(cTensor_Image, "Test/test-current.tga", n, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH);
	}

	// ---- 4. Возвращаем режим обучения ----
	for (uint32_t layer = 0; layer < DiffusionNet.size(); layer++)
	{
		DiffusionNet[layer]->SetUseEMA(false);
		DiffusionNet[layer]->SetInferenceMode(false);
	}
}

/*
//----------------------------------------------------------------------------------------------------
// Универсальный стабильный сэмплер (Точный DDPM при step=1, DDIM при step>1)
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SaveRandomImageDDIM(int32_t step_counter)
{
 GetNoiseTensor(DiffusionNet[0]->GetOutputTensor());
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(true);
  DiffusionNet[layer]->SetInferenceMode(true);
 }
// Шаг перехода. При 1 работает как точный DDPM, при >1 как DDIM
 int32_t step=std::max(1,(int32_t)(TIME_COUNTER/step_counter));
 //eta=1.0 дает точную дисперсию DDPM на любом шаге
 //для детерминированного DDIM (без шума на промежутках) нужно ставить ноль
 float eta=1.0f;


 int32_t t=TIME_COUNTER-1;
 for(int32_t n=0;n<step_counter;n++,t-=step)
 {
  if (t<1) t=1;
  int32_t t_prev=std::max(0,t-step);
  //задаём время
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->SetTimeStep(b,t);
  }
  //вычисляем сеть
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->Forward();
  float alpha_bar_t=sDiffusion.AlphaBar[t];
  //если пришли в 0, принудительно ставим 1.0 для получения чистой картинки
  float alpha_bar_prev=sDiffusion.AlphaBar[t_prev];
  if (t_prev==0) alpha_bar_prev=1.0;
  //коэффициент сохранения текущего состояния
  float s=std::sqrt(alpha_bar_prev/alpha_bar_t);
  //точная дисперсия. (alpha_bar_prev-alpha_bar_t) теперь ВПОЛНЕ ПОЛОЖИТЕЛЬНОЕ
  float sigma=eta*std::sqrt(std::max(0.0f,(1.0f-alpha_bar_prev)/(1.0f-alpha_bar_t)*(alpha_bar_prev-alpha_bar_t)/alpha_bar_prev));
  //коэффициент направления (вычитания шума)
  float dir_xt_coef=std::sqrt(std::max(0.0f,1.0f-alpha_bar_prev-sigma*sigma));
  //итоговый коэффициент для предсказанного сетью шума (уже включает знак минус)
  float c=-s*std::sqrt(std::max(0.0f,1.0f-alpha_bar_t))+dir_xt_coef;

  CTensor<type_t> &input_noise=DiffusionNet[0]->GetOutputTensor();
  CTensor<type_t> &output_noise=DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor();

  //генерируем шум, только если дисперсия больше нуля
  if (sigma>0.0f) GetNoiseTensor(cTensor_Noise);

  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   uint32_t index=0;
   for(uint32_t z=0;z<input_noise.GetSizeZ();z++)
   {
    for(uint32_t y=0;y<input_noise.GetSizeY();y++)
    {
     for(uint32_t x=0;x<input_noise.GetSizeX();x++,index++)
     {
      type_t noise=0;
      if (sigma>0.0f) noise=cTensor_Noise.GetElement(b,z,y,x);
      type_t input=input_noise.GetElement(b,z,y,x);
      type_t output=output_noise.GetElement(b,z,y,x);//предсказанный шум
      type_t prev_noise=(type_t)s*input+(type_t)c*output+(type_t)sigma*noise;
      if (prev_noise>5) prev_noise=5;
      if (prev_noise<-5) prev_noise=-5;
      input_noise.SetElement(b,z,y,x,prev_noise);
     }
    }
   }
  }
  if (t==1) break;
 }

 //сохраняем изображения
 cTensor_Image=DiffusionNet[0]->GetOutputTensor();

 char str[STRING_BUFFER_SIZE];
 static uint32_t counter=0;
 for(uint32_t n=0;n<BATCH_SIZE;n++)
 {
  sprintf(str,"Test/test%05i-%03i.tga",static_cast<int>(counter),static_cast<int>(n));
  SaveImage(cTensor_Image,str,n,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
  if (n==0) SaveImage(cTensor_Image,"Test/test-current.tga",n,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
 }

 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(false);
 }
 //counter++;
}
*/

//----------------------------------------------------------------------------------------------------
//сохранить случайное изображение с сети
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SaveRandomImageDDPM(void)
{
/*
 //задаём сети начальный шум
 GetNoiseTensor(DiffusionNet[0]->GetOutputTensor());
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  //DiffusionNet[layer]->SetUseEMA(true);
  DiffusionNet[layer]->SetInferenceMode(true);
 }
 CTensor<type_t> &input_noise=DiffusionNet[0]->GetOutputTensor();
 CTensor<type_t> &output_noise=DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor();
 CTensor<type_t> &cTensor_Image=DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor();

 for(size_t t=0;t<500;t+=50)
 {
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->SetTimeStep(b,t);
  }
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->Forward();
  char str[STRING_BUFFER_SIZE];
  sprintf(str,"Test/time-%03i.tga",static_cast<int>(t));
  SaveImage(cTensor_Image,str,0,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
 }
 */


 //задаём сети начальный шум
 GetNoiseTensor(DiffusionNet[0]->GetOutputTensor());

 //TODO: ДИАГНОСТИКА
 SaveImage(DiffusionNet[0]->GetOutputTensor(), "Test/step_start.tga", 0, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH);
 //TODO: ДИАГНОСТИКА


 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  //DiffusionNet[layer]->SetUseEMA(true);
  DiffusionNet[layer]->SetInferenceMode(true);
 }


 // Цикл от TIME_COUNTER-1 до 1 ВКЛЮЧИТЕЛЬНО. Шаг t=0 пропускается!
 for(int32_t t=TIME_COUNTER-1;t>=1;t--)
 {

  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->SetTimeStep(b,t);
  }


    //TODO: ДИАГНОСТИКА
  if (t % 100 == 0 || t==TIME_COUNTER-1) {
    char str[256];
    sprintf(str, "Test/step_t%03d.tga", t);
    SaveImage(DiffusionNet[0]->GetOutputTensor(), str, 0, IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH);
    // вывести статистику
    auto &x=DiffusionNet[0]->GetOutputTensor();
    type_t mn=10000000000, mx=-10000000000, sum=0, sum2=0; uint64_t n=0;
    for(uint32_t b=0;b<BATCH_SIZE;b++) for(uint32_t z=0;z<x.GetSizeZ();z++)
     for(uint32_t y=0;y<x.GetSizeY();y++) for(uint32_t u=0;u<x.GetSizeX();u++){
        type_t v=x.GetElement(b,z,y,u);
        mn=std::min(mn,v); mx=std::max(mx,v); sum+=v; sum2+=v*v; n++;
    }
    printf("t=%d  x_t range=[%.3f, %.3f]  mean=%.3f  var=%.3f\n",
           t, mn, mx, sum/n, sum2/n-(sum/n)*(sum/n));
}

  //TODO: ДИАГНОСТИКА


  for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->Forward();

  // Забираем коэффициенты
  float alpha=sDiffusion.Alpha[t];
  float beta=sDiffusion.Beta[t];
  float sqrt_alpha=std::sqrt(alpha);
  type_t sqrt_one_minus_alpha_bar=std::sqrt(std::max(0.0f, 1.0f-sDiffusion.AlphaBar[t]));

  type_t k=(1.0/sqrt_alpha);

  CTensor<type_t> &input_noise=DiffusionNet[0]->GetOutputTensor();
  CTensor<type_t> &output_noise=DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor();

  //GetNoiseTensor(cTensor_Noise);


type_t alpha_t        =sDiffusion.Alpha[t];
type_t alpha_bar_t    =sDiffusion.AlphaBar[t];
type_t alpha_bar_prev =(t > 0) ? sDiffusion.AlphaBar[t-1] : 1.0f;
type_t beta_t         =sDiffusion.Beta[t];

type_t sqrt_alpha_t         =std::sqrt(alpha_t);
type_t sqrt_alpha_bar_t     =std::sqrt(alpha_bar_t);
type_t sqrt_alpha_bar_prev  =std::sqrt(alpha_bar_prev);
type_t sqrt_one_minus_alpha_bar_t=std::sqrt(std::max(0.0f, 1.0f-alpha_bar_t));


  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   uint32_t index=0;
   for(uint32_t z=0;z<input_noise.GetSizeZ();z++)
   {
    for(uint32_t y=0;y<input_noise.GetSizeY();y++)
    {
     for(uint32_t x=0;x<input_noise.GetSizeX();x++,index++)
     {

/*
type_t input =input_noise.GetElement(b, z, y, x);
type_t output=output_noise.GetElement(b, z, y, x);

// 1. Оценка x0
type_t x0_pred=(input-sqrt_one_minus_alpha_bar_t * output) / sqrt_alpha_bar_t;

// 2. Клиппирование x0_pred
if (t<(int32_t)(TIME_COUNTER/2))
{

 if (x0_pred >  1.0f) x0_pred= 1.0f;
 if (x0_pred<-1.0f) x0_pred=-1.0f;
}
// 3. Реконструкция x_{t-1} через DDPM-коэффициенты
// Коэффициент при x0_pred: √ᾱ_{t-1}
// Коэффициент при ε_θ:     √α_t · (1-ᾱ_{t-1}) / √(1-ᾱ_t)
type_t coef_x0 =sqrt_alpha_bar_prev;
type_t coef_eps=sqrt_alpha_t * (1.0f-alpha_bar_prev) / sqrt_one_minus_alpha_bar_t;

type_t prev_noise=coef_x0 * x0_pred+coef_eps * output;

// 4. Добавляем шум (только если не последний шаг)
type_t noise=0.0f;  // если детерминированный режим
// type_t noise=cTensor_Noise.GetElement(b, z, y, x);  // если стохастический
if (t > 1) prev_noise += std::sqrt(beta_t) * noise;

input_noise.SetElement(b, z, y, x, prev_noise);
*/

      type_t noise=0;//cTensor_Noise.GetElement(b,z,y,x);

      type_t input=input_noise.GetElement(b,z,y,x);
      type_t output=output_noise.GetElement(b,z,y,x);

      type_t sqrt_alpha_t    =std::sqrt(alpha_t);
      type_t sqrt_one_minus_ab=std::sqrt(std::max(0.0f, 1.0f-alpha_bar_t));

      type_t eps_coef=(1.0f-alpha_t) / sqrt_one_minus_ab;   // β_t/√(1−ᾱ_t)
      type_t prev_noise=(input-eps_coef * output) / sqrt_alpha_t;

      if (prev_noise>5) prev_noise=5;
      if (prev_noise<-5) prev_noise=-5;

      /*
      // Это в точности: (beta / sqrt(1-alpha_bar)) * epsilon
      type_t net_noise=output*(1.0-alpha)/sqrt_one_minus_alpha_bar;

      // Это в точности: (1 / sqrt(alpha)) * (x_t-net_noise)
      type_t prev_noise=k*(input-net_noise);

      // Добавляем случайный шум, если это не самый последний шаг (t=1)
      // При t=1 мы получаем x_0, и добавлять шум нельзя
      if (t>1) prev_noise+=std::sqrt(beta)*noise;
*/
      input_noise.SetElement(b,z,y,x,prev_noise);

     }
    }
   }
  }


 }
 //сохраняем изображения (они на входе сети)
 cTensor_Image=DiffusionNet[0]->GetOutputTensor();



 char str[STRING_BUFFER_SIZE];
 static uint32_t counter=0;
 for(uint32_t n=0;n<BATCH_SIZE;n++)
 {
  sprintf(str,"Test/test%05i-%03i.tga",static_cast<int>(counter),static_cast<int>(n));
  SaveImage(cTensor_Image,str,n,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
  if (n==0) SaveImage(cTensor_Image,"Test/test-current.tga",n,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
 }
 //cTensor_Image.Print("Image");
 //throw("Стоп");

 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(false);
 }
 //counter++;

}


//----------------------------------------------------------------------------------------------------
//сохранить изображение из набора
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SaveKitImage(void)
{
 char str[STRING_BUFFER_SIZE];
 static std::vector<uint32_t> time_step_array(BATCH_SIZE);
 //накладываем шум на изображение
 for(uint32_t n=0;n<TIME_COUNTER;n++)
 {
  uint32_t t_index=0;
  uint32_t r_index=TrainingImage[t_index].RealImageIndex;
  uint32_t time_step=n;
  //задаём массив времени
  for(size_t b=0;b<BATCH_SIZE;b++)
  {
   time_step_array[b]=time_step;
   //задаём тензор изображения
   type_t *ptr=&RealImage[r_index][0];
   uint32_t size=RealImage[r_index].size();
   cTensor_Image.CopyItemLayerWToDevice(b,ptr,size);
  }
  SetNoisyImage(cTensor_NoisyImage,cTensor_Noise,cTensor_Image,time_step_array);
  sprintf(str,"Test/kit%03i.tga",static_cast<int>(n));
  SaveImage(cTensor_NoisyImage,str,0,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
 }
}

//----------------------------------------------------------------------------------------------------
//обучение нейросети
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::Training(void)
{
 char str_b[STRING_BUFFER_SIZE];

 const double speed=SPEED;
 uint32_t max_iteration=1000000000;//максимальное количество итераций обучения

 uint32_t image_amount=RealImage.size();

 std::string str;

 CCUDATimeSpent cCUDATimeSpent;

 //SaveKitImage();

 while(Iteration<max_iteration)
 {
  SYSTEM::PutMessageToConsole("----------");
  SYSTEM::PutMessageToConsole("Итерация:"+std::to_string(static_cast<long double>(Iteration+1)));

  ExchangeImageIndex(TrainingImageIndex);

  if (Iteration%ITERATION_OF_SAVE_NET==0)
  {
   //DebugVarVsTime();
   //DebugVarVsTimeForImage();
   SYSTEM::PutMessageToConsole("Start save net.");
   SaveNet();
   SaveTrainingParam();
   SYSTEM::PutMessageToConsole("Save net done.");
   SYSTEM::PutMessageToConsole("");
  }

  if (Iteration%ITERATION_OF_SAVE_IMAGE==0)
  {
   SYSTEM::PutMessageToConsole("Start save image.");
   SaveRandomImageDDIM(100);
   SYSTEM::PutMessageToConsole("Save image done.");
   //DebugVarVsTime();
   DebugVarVsTimeForImage();
   //SaveRandomImageDDPM();
  }

  double max_cost=0;
  for(uint32_t batch=0;batch<BATCH_AMOUNT;batch++)
  {
   if (IsExit()==true) throw("Стоп");

   str="Итерация:";
   str+=std::to_string(static_cast<long double>(Iteration+1));
   str+=" минипакет:";
   str+=std::to_string(static_cast<long double>(batch+1));
   str+=" из ";
   str+=std::to_string(static_cast<long double>(BATCH_AMOUNT));
   SYSTEM::PutMessageToConsole(str);

   {
    cCUDATimeSpent.Start();
	//обучаем сеть
    double cost=0;

    for(uint32_t n=0;n<DiffusionNet.size();n++) DiffusionNet[n]->TrainingResetDeltaWeight();

    TrainingDiffusionNet(batch,cost);
    //корректируем веса
    {
     CTimeStamp cTimeStamp("Обновление весов:");
     for(uint32_t n=0;n<DiffusionNet.size();n++) DiffusionNet[n]->TrainingUpdateWeight(speed,Iteration*BATCH_AMOUNT+batch);
    }


    str="Ошибка:";
    str+=std::to_string(static_cast<long double>(cost));
    SYSTEM::PutMessageToConsole(str);

    max_cost+=cost;
   }
   float current_max_cost=max_cost/static_cast<long double>(batch+1);

   float gpu_time=cCUDATimeSpent.Stop();
   sprintf(str_b,"На минипакет ушло:%.2f мс.",gpu_time);
   SYSTEM::PutMessageToConsole(str_b);
   sprintf(str_b,"Общая ошибка:%.2f",current_max_cost);
   SYSTEM::PutMessageToConsole(str_b);
   SYSTEM::PutMessageToConsole("");
  }
  max_cost/=static_cast<long double>(BATCH_AMOUNT);
  sprintf(str_b,"Общая ошибка:%.2f",max_cost);
  SYSTEM::PutMessageToConsole(str_b);
  SYSTEM::PutMessageToConsole("");
  FILE *file=fopen("cost.txt","ab");
  fprintf(file,"%f\r\n",max_cost);
  fclose(file);
  Iteration++;

  //if (max_cost<10) break;
 }
}

//----------------------------------------------------------------------------------------------------
//запуск обучения нейросети
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::TrainingNet(bool mnist)
{
 char str[STRING_BUFFER_SIZE];
 SYSTEM::MakeDirectory("Test");

 cTensor_Image=CTensor<type_t>(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 cTensor_ImageSource=CTensor<type_t>(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 cTensor_NoisyImage=CTensor<type_t>(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 cTensor_Error=CTensor<type_t>(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 cTensor_Noise=CTensor<type_t>(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 cTensor_SqrtAlphaBar=CTensor<type_t>(BATCH_SIZE,1,1,1);
 cTensor_OneMinusAlphaBar=CTensor<type_t>(BATCH_SIZE,1,1,1);

 CreateDiffusionNet();

 for(uint32_t n=0;n<DiffusionNet.size();n++)
 {
  DiffusionNet[n]->Reset();
  DiffusionNet[n]->EnableEMA(true);//-копируем случайно инициализированные тензоры в средние веса
 }

 LoadNet();//одновременно будут загружены средние веса

 //включаем обучение
 for(uint32_t n=0;n<DiffusionNet.size();n++)
 {
  DiffusionNet[n]->SetInferenceMode(false);
  DiffusionNet[n]->TrainingModeAdam(0.9,0.999);
  DiffusionNet[n]->TrainingStart();
  //DiffusionNet[n]->EnableEMA(true);-это скопирует текущие настройки сети, а не из файла средних
 }

 //загружаем изображения
 //if (LoadMNISTImage("mnist.bin",IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH,RealImage,RealImageIndex)==false)
 if (LoadImage("RealImage",IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH,RealImage,TrainingImageIndex)==false)
 {
  SYSTEM::PutMessage("Не удалось загрузить образы изображений!");
  return;
 }
 SYSTEM::PutMessage("Образы изображений загружены.");
 //инициализируем параметры диффузии
 InitDiffusion();

 //создаём обучающий набор
 uint32_t scale=1;//расширение набора
 uint32_t i=0;
 TrainingImage.resize(RealImage.size()*scale);
 TrainingImageIndex.resize(RealImage.size()*scale);
 for(uint32_t n=0;n<RealImage.size();n++)
 {
  for(uint32_t m=0;m<scale;m++,i++)
  {
   TrainingImage[i].RealImageIndex=n;
   TrainingImageIndex[i]=n;
  }
 }


//нормлизуем
double sum[3]={0,0,0}, sum2[3]={0,0,0};
uint64_t cnt=0;
const uint32_t plane=IMAGE_HEIGHT*IMAGE_WIDTH; // элементов в слое канала
for(uint32_t idx=0;idx<RealImage.size();idx++)
 for(uint32_t z=0;z<3;z++)
  for(uint32_t i=0;i<plane;i++)
  {
   double v=RealImage[idx][z*plane+i]; // слой z идёт подряд: z*plane+i
   sum[z]+=v;
   sum2[z]+=(double)v*v;
  }
cnt=(uint64_t)RealImage.size()*plane;

for(uint32_t z=0;z<3;z++)
{
 ChannelMean[z]=sum[z]/cnt;
 ChannelSigma[z]=sqrt(sum2[z]/cnt-ChannelMean[z]*ChannelMean[z]);
 if (ChannelSigma[z]<1e-6) ChannelSigma[z]=1e-6;
 printf("ch%u: mean=%+.4f std=%.4f\n",z,ChannelMean[z],ChannelSigma[z]);
}
for(uint32_t idx=0;idx<RealImage.size();idx++)
 for(uint32_t z=0;z<3;z++)
  for(uint32_t i=0;i<plane;i++)
   RealImage[idx][z*plane+i]=(RealImage[idx][z*plane+i]-ChannelMean[z])/ChannelSigma[z];




/*
 for(size_t n=0;n<RealImage.size();n++)
 {
  type_t *ptr=&RealImage[n][0];
  uint32_t size=RealImage[n].size();
  for(size_t c=0;c<IMAGE_DEPTH;c++)
  {
   for(size_t m=0;m<IMAGE_WIDTH*IMAGE_HEIGHT;m++)
   {
    float v=ptr[m+c*IMAGE_WIDTH*IMAGE_HEIGHT];
    AverageChannel[c]+=v;
   }
  }
 }
 AverageChannel[0]/=static_cast<double>(RealImage.size()*IMAGE_WIDTH*IMAGE_HEIGHT);
 AverageChannel[1]/=static_cast<double>(RealImage.size()*IMAGE_WIDTH*IMAGE_HEIGHT);
 AverageChannel[2]/=static_cast<double>(RealImage.size()*IMAGE_WIDTH*IMAGE_HEIGHT);
 //вычитаем среднее
 for(size_t n=0;n<RealImage.size();n++)
 {
  type_t *ptr=&RealImage[n][0];
  uint32_t size=RealImage[n].size();
  for(size_t c=0;c<IMAGE_DEPTH;c++)
  {
   for(size_t m=0;m<IMAGE_WIDTH*IMAGE_HEIGHT;m++)
   {
    float &v=ptr[m+c*IMAGE_WIDTH*IMAGE_HEIGHT];
    v-=AverageChannel[c];
   }
  }
 }
 */




/*

 //добавляем отражённые по горизонтали
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.reserve(size_img*2);
  TrainingImageIndex.reserve(size_img*2);
  uint32_t index=size_img;
  for(uint32_t n=0;n<size_img;n++,index++)
  {
   STrainingImage sTrainingImage=TrainingImage[n];
   sTrainingImage.sImageTransformation.FlipHorizontal=true;
   TrainingImage.push_back(sTrainingImage);
   TrainingImageIndex.push_back(index);
  }
 }*/
 /*

 //добавляем с изменённой яркостью
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.resize(size_img*2);
  TrainingImageIndex.resize(size_img*2);
  for(uint32_t n=0;n<size_img;n++)
  {
   TrainingImage[n+size_img]=TrainingImage[n];
   TrainingImage[n+size_img].sImageTransformation.ScaleZ[0]=0.9;
   TrainingImageIndex[n+size_img]=n+size_img;
  }
 }

 //добавляем с изменёнными цветами
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.resize(size_img*2);
  TrainingImageIndex.resize(size_img*2);
  for(uint32_t n=0;n<size_img;n++)
  {
   TrainingImage[n+size_img]=TrainingImage[n];
   TrainingImage[n+size_img].sImageTransformation.ScaleZ[1]=0.9;
   TrainingImage[n+size_img].sImageTransformation.ScaleZ[2]=0.9;
   TrainingImageIndex[n+size_img]=n+size_img;
  }
 }*/
/*
 //добавляем со сдвигом
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.reserve(size_img*2);
  TrainingImageIndex.reserve(size_img*2);
  uint32_t index=size_img;
  for(uint32_t n=0;n<size_img;n++,index++)
  {
   STrainingImage sTrainingImage=TrainingImage[n];
   sTrainingImage.sImageTransformation.OffsetX=1;
   TrainingImage.push_back(sTrainingImage);
   TrainingImageIndex.push_back(index);
  }
 }

 //со сдвигом
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.reserve(size_img*2);
  TrainingImageIndex.reserve(size_img*2);
  uint32_t index=size_img;
  for(uint32_t n=0;n<size_img;n++,index++)
  {
   STrainingImage sTrainingImage=TrainingImage[n];
   if (sTrainingImage.sImageTransformation.OffsetX!=0) continue;//удваивать обычные изображения нет никакого смысла
   sTrainingImage.sImageTransformation.OffsetX=-1;
   TrainingImage.push_back(sTrainingImage);
   TrainingImageIndex.push_back(index);
  }
 }

//добавляем со сдвигом
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.reserve(size_img*2);
  TrainingImageIndex.reserve(size_img*2);
  uint32_t index=size_img;
  for(uint32_t n=0;n<size_img;n++,index++)
  {
   STrainingImage sTrainingImage=TrainingImage[n];
   sTrainingImage.sImageTransformation.OffsetY=1;
   TrainingImage.push_back(sTrainingImage);
   TrainingImageIndex.push_back(index);
  }
 }

 //со сдвигом
 {
  uint32_t size_img=TrainingImage.size();
  TrainingImage.reserve(size_img*2);
  TrainingImageIndex.reserve(size_img*2);
  uint32_t index=size_img;
  for(uint32_t n=0;n<size_img;n++,index++)
  {
   STrainingImage sTrainingImage=TrainingImage[n];
   if (sTrainingImage.sImageTransformation.OffsetY!=0) continue;//удваивать обычные изображения нет никакого смысла
   sTrainingImage.sImageTransformation.OffsetY=-1;
   TrainingImage.push_back(sTrainingImage);
   TrainingImageIndex.push_back(index);
  }
 }
*/

 //дополняем набор до кратного размеру пакета
 uint32_t image_amount=TrainingImage.size();
 BATCH_AMOUNT=image_amount/BATCH_SIZE;
 if (BATCH_AMOUNT==0) BATCH_AMOUNT=1;
 if (image_amount%BATCH_SIZE!=0)
 {
  uint32_t index=0;
  for(uint32_t n=image_amount%BATCH_SIZE;n<BATCH_SIZE;n++,index++)
  {
   TrainingImageIndex.push_back(TrainingImageIndex[index%image_amount]);
  }
  image_amount=TrainingImageIndex.size();
  BATCH_AMOUNT=image_amount/BATCH_SIZE;
 }

 sprintf(str,"Исходных изображений:%i Обучающих изображений:%i Минипакетов:%i",static_cast<int>(RealImage.size()),static_cast<int>(image_amount),static_cast<int>(BATCH_AMOUNT));
 SYSTEM::PutMessageToConsole(str);
/*
 //тест сохранения изображений
 static std::vector<typename CModelMain<type_t>::SImageTransformation> sImageTransformation_List(BATCH_SIZE);//список преобразования изображений
 for(uint32_t n=0;n<TrainingImageIndex.size();n+=BATCH_SIZE)
 {
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   uint32_t training_index=TrainingImageIndex[n+b];
   uint32_t real_index=TrainingImage[training_index].RealImageIndex;
   //задаём тензор изображения
   type_t *ptr=&RealImage[real_index][0];
   uint32_t size=RealImage[real_index].size();
   cTensor_ImageSource.CopyItemLayerWToDevice(b,ptr,size);
   sImageTransformation_List[b]=TrainingImage[training_index].sImageTransformation;
  }
  //преобразуем изображения в зависимости от настроек
  TransformationImage(cTensor_Image,cTensor_ImageSource,sImageTransformation_List);
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   char str[STRING_BUFFER_SIZE];
   sprintf(str,"Test/out%04i.tga",static_cast<int>(n+b));
   SaveImage(cTensor_Image,str,b,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
  }
 }
 throw("Stop");
*/


 //загружаем параметры обучения
 LoadTrainingParam();


/*
 //тест обратного распространения (проверка, что для каждого W тензор одинаков)
 //создаём тензор входных изображений
 uint32_t time_step=100;
 for(uint32_t b=0;b<BATCH_SIZE;b++)
 {
  //задаём временную метку
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->SetTimeStep(b,time_step);
 }
 double max=1;
 double min=-1;
 double average=0;//(max+min)/2.0;
 double log_var=1;//(average-min)/3.0;

 static std::random_device rd;
 std::mt19937_64 gen(rd());//ускоренный генератор _64
 std::normal_distribution<type_t> dist(average,log_var);
 //задаём входной тензор
 CTensor<type_t> &cTensor_Input=DiffusionNet[0]->GetOutputTensor();
 for(size_t z=0;z<cTensor_Input.GetSizeZ();z++)
 {
  for(size_t y=0;y<cTensor_Input.GetSizeY();y++)
  {
   for(size_t x=0;x<cTensor_Input.GetSizeX();x++)
   {
    type_t r=dist(gen);
    for(size_t w=0;w<cTensor_Input.GetSizeW();w++)
    {
     cTensor_Input.SetElement(w,z,y,x,r);
    }
   }
  }
 }
 //задаём тензор ошибки
 CTensor<type_t> &cTensor_Output=DiffusionNet.back()->GetOutputTensor();
 for(size_t z=0;z<cTensor_Output.GetSizeZ();z++)
 {
  for(size_t y=0;y<cTensor_Output.GetSizeY();y++)
  {
   for(size_t x=0;x<cTensor_Output.GetSizeX();x++)
   {
    type_t r=dist(gen);
    for(size_t w=0;w<cTensor_Output.GetSizeW();w++)
    {
     cTensor_Output.SetElement(w,z,y,x,r);
    }
   }
  }
 }
 //вычисляем сеть
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++) DiffusionNet[layer]->Forward();
 //вычисляем ошибку
 CTensorMath<type_t>::Sub(cTensor_Error,DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor(),cTensor_Output,2,2);
 //задаём ошибку
 DiffusionNet[DiffusionNet.size()-1]->GetDeltaTensor()=cTensor_Error;
 //выполняем вычисление весов
 for(uint32_t m=0,n=DiffusionNet.size()-1;m<DiffusionNet.size();m++,n--) DiffusionNet[n]->TrainingBackward();
 //сравниваем дельты
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  if (DiffusionNet[layer]->GetDeltaTensor().CompareToW("W",false)==false) printf("Error layer:%i\r\n",layer);
 }
 throw("Завершено");
*/



















 //запускаем обучение
 Training();
 //отключаем обучение
 for(uint32_t n=0;n<DiffusionNet.size();n++) DiffusionNet[n]->TrainingStop();

 SaveNet();
}


//----------------------------------------------------------------------------------------------------
//!инициализация параметров диффузии
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::InitDiffusion(void)
{
 sDiffusion.Init(TIME_COUNTER);
}

#ifdef USE_GPU_NORMAL_RANDOM_GENERATOR_FOR_DIFFUSION_NET
//----------------------------------------------------------------------------------------------------
//заполнить тензор зашумлённым изображением
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SetNoisyImage(CTensor<type_t> &cTensor_NoisyImage,CTensor<type_t> &cTensor_Noise,const CTensor<type_t> &cTensor_Image,const std::vector<uint32_t> &time_step_array)
{
 //вычисляем коэффициенты для текущего шага и заполняем тензоры
 for(size_t n=0;n<time_step_array.size();n++)
 {
  uint32_t time_step=time_step_array[n];
  type_t sqrt_alpha_bar=std::sqrt(sDiffusion.AlphaBar[time_step]);
  type_t sqrt_one_minus_alpha_bar=std::sqrt(std::max(0.0f, 1.0f-sDiffusion.AlphaBar[time_step]));
  cTensor_SqrtAlphaBar.SetElement(n,0,0,0,sqrt_alpha_bar);
  cTensor_OneMinusAlphaBar.SetElement(n,0,0,0,sqrt_one_minus_alpha_bar);
 }
 CTensorRandom<type_t>::GetNoiseImageAndNoise(cTensor_NoisyImage,cTensor_Noise,cTensor_Image,cTensor_SqrtAlphaBar,cTensor_OneMinusAlphaBar);
}
//----------------------------------------------------------------------------------------------------
//!получить тензор шума
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::GetNoiseTensor(CTensor<type_t> &cTensor)
{
 CTensorRandom<type_t>::SetNormalNoise(cTensor);
}
#endif

#ifndef USE_GPU_NORMAL_RANDOM_GENERATOR_FOR_DIFFUSION_NET
//----------------------------------------------------------------------------------------------------
//заполнить тензор зашумлённым изображением
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::SetNoisyImage(CTensor<type_t> &cTensor_NoisyImage,CTensor<type_t> &cTensor_Noise,const CTensor<type_t> &cTensor_Image,const std::vector<uint32_t> &time_step_array)
{
 if (time_step_array.size()!=BATCH_SIZE) throw("Размерность вектора временного шага отличается от количества элементов пакета!") ;

 GetNoiseTensor(cTensor_Noise);

 //применяем шум к изображению
 size_t index=0;
 type_t *noise_ptr=cTensor_Noise.GetColumnPtr(0,0,0);
 const type_t *image_ptr=cTensor_Image.GetColumnPtr(0,0,0);
 type_t *noisyimage_ptr=cTensor_NoisyImage.GetColumnPtr(0,0,0);

 for(uint32_t w=0;w<cTensor_Noise.GetSizeW();w++)
 {
  uint32_t time_step=time_step_array[w];
  type_t sqrt_alpha_bar=std::sqrt(sDiffusion.AlphaBar[time_step]);
  type_t sqrt_one_minus_alpha_bar=std::sqrt(std::max(0.0f,1.0f-sDiffusion.AlphaBar[time_step]));
  for(uint32_t z=0;z<cTensor_Noise.GetSizeZ();z++)
  {
   for(uint32_t y=0;y<cTensor_Noise.GetSizeY();y++)
   {
    for(uint32_t x=0;x<cTensor_Noise.GetSizeX();x++,index++,noise_ptr++,noisyimage_ptr++,image_ptr++)
    {
     type_t noise=*noise_ptr;
     type_t image=*image_ptr;
     type_t value=sqrt_alpha_bar*image+sqrt_one_minus_alpha_bar*noise;
     *noisyimage_ptr=value;
    }
   }
  }
 }
}
//----------------------------------------------------------------------------------------------------
//!получить тензор шума
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::GetNoiseTensor(CTensor<type_t> &cTensor)
{
 double max=1;
 double min=-1;
 double average=0;//(max+min)/2.0;
 double log_var=1;//(average-min)/3.0;

 static std::random_device rd;
 std::mt19937_64 gen(rd());//ускоренный генератор _64
 std::normal_distribution<type_t> dist(average,log_var);

 type_t *noise_ptr=cTensor.GetColumnPtr(0,0,0);

 for(uint32_t w=0;w<cTensor.GetSizeW();w++)
 {
  for(uint32_t z=0;z<cTensor.GetSizeZ();z++)
  {
   for(uint32_t y=0;y<cTensor.GetSizeY();y++)
   {
    for(uint32_t x=0;x<cTensor.GetSizeX();x++,noise_ptr++)
    {
     *noise_ptr=dist(gen);
     /*
     type_t value=static_cast<type_t>(CRandom<type_t>::GetGaussRandValue(average,log_var));
     while(value<min || value>max) value=static_cast<type_t>(CRandom<type_t>::GetGaussRandValue(average,log_var));//åñëè ýòî ïðîèçîøëî ãåíåðèðóåì íîâîå ÷èñëî.
     *noise_ptr=value;
     */
    }
   }
  }
 }
}
#endif

//----------------------------------------------------------------------------------------------------
// диагностика: Var(eps_theta) как функция от t
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::DebugVarVsTime(void)
{
 SYSTEM::PutMessageToConsole("=== Var(eps_theta) vs t ===");
 // запоминаем текущий режим и переключаемся в инференс
 uint32_t net_size=static_cast<uint32_t>(DiffusionNet.size());
 for(uint32_t layer=0;layer<net_size;layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(true);
 }
 // фиксированный входной шум x_t
 CTensor<type_t> x_test(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 GetNoiseTensor(x_test);
 x_test.CopyToDevice();
 // массив шагов, на которых проверяем
 std::vector<uint32_t> test_time;
 for(uint32_t t=0;t<TIME_COUNTER;t+=100) test_time.push_back(t);
 test_time.push_back(TIME_COUNTER-1);
 for(uint32_t n=0;n<test_time.size();n++)
 {
  uint32_t t=test_time[n];
  //подаём на вход сети
  DiffusionNet[0]->GetOutputTensor()=x_test;
  //задаём время всем слоям
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t layer=0;layer<net_size;layer++) DiffusionNet[layer]->SetTimeStep(b,t);
  }
  //вычисляем сеть
  for(uint32_t layer=0;layer<net_size;layer++) DiffusionNet[layer]->Forward();
  //считаем Var(eps_theta)
  CTensor<type_t> &out=DiffusionNet.back()->GetOutputTensor();
  double sum=0;
  double sum2=0;
  uint64_t cnt=0;
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t z=0;z<out.GetSizeZ();z++)
   {
    for(uint32_t y=0;y<out.GetSizeY();y++)
    {
     for(uint32_t x=0;x<out.GetSizeX();x++)
     {
      double v=static_cast<double>(out.GetElement(b,z,y,x));
      sum+=v;
      sum2+=v*v;
      cnt++;
     }
    }
   }
  }
  double mean=sum/cnt;
  double var=sum2/cnt-mean*mean;
  char str[STRING_BUFFER_SIZE];
  snprintf(str,STRING_BUFFER_SIZE,"t=%4u  mean=%+.5f  var=%.5f",t,mean,var);
  SYSTEM::PutMessageToConsole(str);
 }
 for(uint32_t layer=0;layer<net_size;layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(false);
 }
 SYSTEM::PutMessageToConsole("===========================");
}

//----------------------------------------------------------------------------------------------------
// диагностика: Var(eps_theta) как функция от t для изображений
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::DebugVarVsTimeForImage(void)
{
 SYSTEM::PutMessageToConsole("=== Var(eps_theta) vs t for image ===");
 //запоминаем текущий режим и переключаемся в инференс, 600, 700, 800, 900, 999
 uint32_t net_size=static_cast<uint32_t>(DiffusionNet.size());
 for(uint32_t layer=0;layer<net_size;layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(true);
 }
 //задаём реальные изображения
 CTensor<type_t> x0(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
 for(uint32_t b=0;b<BATCH_SIZE;b++)
 {
  uint32_t index=b%RealImage.size();
  type_t *ptr=&RealImage[index][0];
  uint32_t size=RealImage[index].size();
  x0.CopyItemLayerWToDevice(b,ptr,size);
 }
 //фиксированный входной шум x_t
 CTensor<type_t> x_test(BATCH_SIZE, IMAGE_DEPTH, IMAGE_HEIGHT, IMAGE_WIDTH);
 GetNoiseTensor(x_test);
 x_test.CopyToDevice();
 //массив шагов, на которых проверяем
 std::vector<uint32_t> test_time;
 for(uint32_t t=0;t<TIME_COUNTER;t+=10) test_time.push_back(t);
 test_time.push_back(TIME_COUNTER-1);

 for(uint32_t n=0;n<test_time.size();n++)
 {
  uint32_t t=test_time[n];
  //генерируем эпсилон
  CTensor<type_t> eps(BATCH_SIZE,IMAGE_DEPTH,IMAGE_HEIGHT,IMAGE_WIDTH);
  GetNoiseTensor(eps);
  //вычисляем
  type_t alpha=std::sqrt(sDiffusion.AlphaBar[t]);
  type_t beta=std::sqrt(1.0f-sDiffusion.AlphaBar[t]);
  CTensor<type_t> xt=alpha*x0+beta*eps;
  //вычисляем сеть
  DiffusionNet[0]->GetOutputTensor()=xt;
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t layer=0;layer<net_size;layer++) DiffusionNet[layer]->SetTimeStep(b,t);
  }
  for(uint32_t layer=0;layer<net_size;layer++)
  {
   DiffusionNet[layer]->Forward();
  }
  //считаем Var(eps_theta)
  CTensor<type_t> &out=DiffusionNet.back()->GetOutputTensor();
  double sum=0;
  double sum2=0;
  uint64_t cnt=0;
  double err=0;
  for(uint32_t b=0;b<BATCH_SIZE;b++)
  {
   for(uint32_t z=0;z<out.GetSizeZ();z++)
   {
    for(uint32_t y=0;y<out.GetSizeY();y++)
    {
     for(uint32_t x=0;x<out.GetSizeX();x++)
     {
      double v=static_cast<double>(out.GetElement(b,z,y,x));
      sum+=v;
      sum2+=v*v;
      cnt++;
      err+=fabs(static_cast<double>(out.GetElement(b,z,y,x))-static_cast<double>(eps.GetElement(b,z,y,x)));
     }
    }
   }
  }
  err/=static_cast<double>(cnt);
  double mean=sum/cnt;
  double var=sum2/cnt-mean*mean;
  char str[STRING_BUFFER_SIZE];
  snprintf(str,STRING_BUFFER_SIZE,"t=%4u  mean=%+.5f  var=%.5f  mean_abs_err=%.4f",t,mean,var,err);
  SYSTEM::PutMessageToConsole(str);
 }
 for(uint32_t layer=0;layer<net_size;layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(false);
 }
 SYSTEM::PutMessageToConsole("===========================");
}



//----------------------------------------------------------------------------------------------------
// Тест восстановления x0: real → x_t = √ᾱ·real + √(1−ᾱ)·ε → ε_θ → x̂0 = (x_t − √(1−ᾱ)·ε_θ)/√ᾱ
// Для каждого t из списка: сохраняет real | x_t | x̂0 (первые 2 картинки батча),
// печатает MAE/RMS ошибки ε и x̂0, статистику x̂0 (до клиппа) и долю клиппнутых пикселей.
//
// real_image — РЕАЛЬНЫЕ картинки РОВНО в том виде, в каком их видит сеть при обучении
// (тот же масштаб/предобработка, ДО зашумления). Число картинок = BATCH_SIZE.
// Требуются инклуды: <random>, <vector>, <cmath>, <cstdio>, <cstdint>
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::TestX0Restoration(CTensor<type_t> &real_image,const std::vector<int32_t> &t_list)
{
 SYSTEM::MakeDirectory("Test/X0");

 CTensor<type_t> &x_t=DiffusionNet[0]->GetOutputTensor(); // вход сети, он же буфер x_t
 const uint32_t W=x_t.GetSizeX();
 const uint32_t H=x_t.GetSizeY();
 const uint32_t Z=x_t.GetSizeZ();
 const uint32_t B=BATCH_SIZE;

 // ---- 0. Статистика РЕАЛЬНЫХ данных по каналам (закрывает вопрос о дисперсии данных) ----
 for(uint32_t z=0;z<Z;z++)
 {
  double s=0,s2=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t y=0;y<H;y++)
    for(uint32_t x=0;x<W;x++)
    {
     double v=real_image.GetElement(b,z,y,x);
     s+=v; s2+=v*v;
    }
  uint64_t cnt=(uint64_t)B*H*W;
  double m=s/cnt;
  printf("real ch%u: mean=%.4f var=%.4f std=%.4f\n",z,m,s2/cnt-m*m,std::sqrt(s2/cnt-m*m));
 }

 // ---- 1. Режим инференса + EMA-веса (как в сэмплере) ----
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(true);
  DiffusionNet[layer]->SetInferenceMode(true);
 }

 CTensor<type_t> &eps_out=DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor(); // ε_θ
 std::vector<type_t> eps_vec((size_t)B*Z*H*W); // сохранённый шум — для err(ε̂,ε)
 std::mt19937 rng;                             // детерминированный шум
 std::normal_distribution<type_t> gauss(0.0f,1.0f);

 printf("---- TestX0Restoration ----\n");
 for(size_t ti=0;ti<t_list.size();ti++)
 {
  int32_t t=t_list[ti];
  if(t<1) t=1;
  if(t>TIME_COUNTER-1) t=TIME_COUNTER-1;

  type_t ab_t=sDiffusion.AlphaBar[t];
  type_t sqrt_ab=std::sqrt(std::max((type_t)1e-20f,ab_t));
  type_t sqrt_1m=std::sqrt(std::max((type_t)0.0f,(type_t)1.0f-ab_t));

  // ---- 2. x_t = √ᾱ·x0 + √(1−ᾱ)·ε; ε один и тот же для всех t (seed фиксирован) ----
  rng.seed(12345);
  size_t idx=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t z=0;z<Z;z++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++,idx++)
     {
      type_t e=gauss(rng);
      eps_vec[idx]=e;
      type_t x0=real_image.GetElement(b,z,y,x);
      x_t.SetElement(b,z,y,x,sqrt_ab*x0+sqrt_1m*e);
     }

  char str[256];
  for(uint32_t b=0;b<B&&b<2;b++)
  {
   sprintf(str,"Test/X0/x0_t%03d_real_%u.tga",t,b);
   SaveImage(real_image,str,b,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
   sprintf(str,"Test/X0/x0_t%03d_in_%u.tga",t,b);
   SaveImage(x_t,str,b,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
  }

  // ---- 3. Прогон сети ----
  for(uint32_t b=0;b<BATCH_SIZE;b++)
   for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
    DiffusionNet[layer]->SetTimeStep(b,t);
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
   DiffusionNet[layer]->Forward();

  // ---- 4. Метрики + x̂0; x̂0 перезаписываем в x_t и сохраняем ----
  double mae_eps=0,mse_eps=0,mae_x0=0,x0m=0,x0m2=0;
  uint64_t clipped=0,total=0;
  idx=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t z=0;z<Z;z++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++,idx++)
     {
      type_t xt=x_t.GetElement(b,z,y,x);                     // зашумлённый вход
      type_t ep=eps_out.GetElement(b,z,y,x);                 // ε_θ сети
      type_t e=eps_vec[idx];                                 // истинный ε
      type_t x0p=(xt-sqrt_1m*ep)/sqrt_ab;                    // восстановление x0
      if(!std::isfinite(x0p)) x0p=0;

      double d1=std::fabs((double)(ep-e));
      mae_eps+=d1; mse_eps+=(double)(ep-e)*(ep-e);
      double d2=std::fabs((double)(x0p-real_image.GetElement(b,z,y,x)));
      mae_x0+=d2;
      x0m+=(double)x0p; x0m2+=(double)x0p*x0p;

      type_t x0c=x0p;
      if(x0c>(type_t)1.0f){ x0c=(type_t)1.0f; clipped++; }
      if(x0c<(type_t)-1.0f){ x0c=(type_t)-1.0f; clipped++; }
      x_t.SetElement(b,z,y,x,x0c);
      total++;
     }


  for(uint32_t b=0;b<B&&b<2;b++)
  {
   sprintf(str,"Test/X0/x0_t%03d_pred_%u.tga",t,b);
   SaveImage(x_t,str,b,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
  }

  double n=(double)total,mm=x0m/n;
  printf("t=%3d: eps MAE=%.4f RMS=%.4f | x0 MAE=%.4f | x0pred mean=%.3f var=%.3f | clip=%.2f%%\n",
   t,mae_eps/n,std::sqrt(mse_eps/n),mae_x0/n,mm,x0m2/n-mm*mm,100.0*(double)clipped/n);
 }

 // ---- 5. Возвращаем режим обучения ----
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(false);
 }
}


//----------------------------------------------------------------------------------------------------
// TestX0Restoration2 — расширенная диагностика на РЕАЛЬНЫХ данных. Сигнатура и поток
// данных совпадают со старым TestX0Restoration: real_image — РЕАЛЬНЫЕ картинки ровно
// в том виде, в каком их видит сеть при обучении (нормализованные), число = BATCH_SIZE.
//
// Один запуск отвечает на 4 вопроса:
//  1) HF_SIG — доля ВЧ-энергии (box3×3 high-pass) реальных картинок; печатается
//     строкой ">>> USE IN SAMPLER v5: HF_SIG = ..." — подставить в сэмплер v5.
//  2) HF_state(t) — эталонная кривая ВЧ-энергии forward-состояний x_t=√ᾱ·x0+√(1−ᾱ)·ε;
//     сравнить со строками "noise-budget t=...: HF=..." из лога сэмплера на тех же t.
//  3) Разложение ε̂ = a·ε + h: a-echo — сколько шума модель реально видит,
//     Var_h = Var[ε̂] − a² — галлюцинированный шум; им каждый шаг вбрасывается в
//     состояние (√(1−ᾱ_p)·h) и накапливается. Стабильный избыток:
//     pred_exc = (1−ᾱ)·Var_h/(1−(1−ᾱ)·a²) — сравнить с (n2−sched) из лога v5.
//  4) Характер ошибки x̂0: HF_err поля (x̂0−x0): ≈0.85+ → ошибка-зерно (сэмплерная);
//     ≈0.1-0.2 → ошибка-гладкость (модель недодетализирует → retrain min-SNR γ=20).
//     HF_x0p < HF_x0 на малых t → модель систематически глаже данных.
//
// Картинки сохраняются ДЕНОРМАЛИЗОВАННЫМИ (v·ChannelSigma+ChannelMean) — фикс старого бага.
// Требуются инклуды: <random>, <vector>, <cmath>, <cstdio>, <cstdint>
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CModelBasicDiffusion<type_t>::TestX0Restoration2(CTensor<type_t> &real_image,const std::vector<int32_t> &t_list)
{
 SYSTEM::MakeDirectory("Test/X0");

 CTensor<type_t> &x_t=DiffusionNet[0]->GetOutputTensor();  // вход сети, он же буфер x_t
 const uint32_t W=x_t.GetSizeX();
 const uint32_t H=x_t.GetSizeY();
 const uint32_t Z=x_t.GetSizeZ();
 const uint32_t B=BATCH_SIZE;
 const size_t TOTAL=(size_t)B*Z*H*W;
 static const type_t X0_AMP_CAP=(type_t)30.0f;             // тот же cap, что в сэмплере v5
 const uint32_t SAVE_IMG_COUNT=(B<2?B:2);                  // сколько картинок батча сохранять

 // ---- копия реальных картинок (real_image переиспользуется как буфер вывода) ----
 std::vector<type_t> x0_vec(TOTAL);
 for(uint32_t b=0;b<B;b++)
  for(uint32_t z=0;z<Z;z++)
   for(uint32_t y=0;y<H;y++)
    for(uint32_t x=0;x<W;x++)
     x0_vec[((size_t)b*Z+z)*H*W+(size_t)y*W+x]=real_image.GetElement(b,z,y,x);

 // ---- вспом: mean/var/HF на плоском векторе [b][z][y][x] (тот же box3×3, что в сэмплере) ----
 auto StatsHFVec=[&](std::vector<type_t> &v,double &mean,double &var,double &hf)
 {
  double s=0,s2=0,hs=0,hs2=0;
  uint64_t cnt=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t z=0;z<Z;z++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++)
     {
      double val=v[((size_t)b*Z+z)*H*W+(size_t)y*W+x];
      s+=val; s2+=val*val;
      double acc=0;
      for(int32_t dy=-1;dy<=1;dy++)
       for(int32_t dx=-1;dx<=1;dx++)
       {
        int32_t yy=(int32_t)y+dy; if(yy<0) yy=0; if(yy>=(int32_t)H) yy=(int32_t)H-1;
        int32_t xx=(int32_t)x+dx; if(xx<0) xx=0; if(xx>=(int32_t)W) xx=(int32_t)W-1;
        acc+=v[((size_t)b*Z+z)*H*W+(size_t)yy*W+xx];
       }
      double hp=val-acc/9.0;
      hs+=hp; hs2+=hp*hp;
      cnt++;
     }
  mean=s/cnt;
  var=s2/cnt-mean*mean;
  double hm=hs/cnt;
  double hvar=hs2/cnt-hm*hm;
  hf=(var>1e-12)?hvar/var:0.0;
 };

 // ---- вспом: HF на тензоре (для x_t) ----
 auto StatsHFTensor=[&](CTensor<type_t> &tens,double &mean,double &var,double &hf)
 {
  double s=0,s2=0,hs=0,hs2=0;
  uint64_t cnt=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t z=0;z<Z;z++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++)
     {
      double val=tens.GetElement(b,z,y,x);
      s+=val; s2+=val*val;
      double acc=0;
      for(int32_t dy=-1;dy<=1;dy++)
       for(int32_t dx=-1;dx<=1;dx++)
       {
        int32_t yy=(int32_t)y+dy; if(yy<0) yy=0; if(yy>=(int32_t)H) yy=(int32_t)H-1;
        int32_t xx=(int32_t)x+dx; if(xx<0) xx=0; if(xx>=(int32_t)W) xx=(int32_t)W-1;
        acc+=tens.GetElement(b,z,(uint32_t)yy,(uint32_t)xx);
       }
      double hp=val-acc/9.0;
      hs+=hp; hs2+=hp*hp;
      cnt++;
     }
  mean=s/cnt;
  var=s2/cnt-mean*mean;
  double hm=hs/cnt;
  double hvar=hs2/cnt-hm*hm;
  hf=(var>1e-12)?hvar/var:0.0;
 };

 // ---- вспом: денормализация вектора в real_image (батч-элемент 0) и сохранение ----
 // scale=1.0 → обычное сохранение; scale=3.0 → ошибка ×3 (среднее не прибавляется)
 auto SaveDenormVec=[&](std::vector<type_t> &v,const char* path,uint32_t b,double scale)
 {
  for(uint32_t z=0;z<Z;z++)
   for(uint32_t y=0;y<H;y++)
    for(uint32_t x=0;x<W;x++)
    {
     type_t val=v[((size_t)b*Z+z)*H*W+(size_t)y*W+x];
     if(scale==1.0) val=val*ChannelSigma[z]+ChannelMean[z];
     else val=val*(type_t)scale;
     real_image.SetElement(0,z,y,x,val);
    }
  SaveImage(real_image,path,0,IMAGE_WIDTH,IMAGE_HEIGHT,IMAGE_DEPTH);
 };

 // ---- 0. Статистика РЕАЛЬНЫХ данных: per-channel mean/var/std (как в старом тесте) + HF ----
 printf("---- TestX0Restoration2 ----\n");
 printf("=== Real data stats (normalized space) ===\n");
 {
  double ch_hf_sum=0;
  for(uint32_t z=0;z<Z;z++)
  {
   double s=0,s2=0,hs=0,hs2=0;
   uint64_t cnt=0;
   for(uint32_t b=0;b<B;b++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++)
     {
      double val=real_image.GetElement(b,z,y,x);
      s+=val; s2+=val*val;
      double acc=0;
      for(int32_t dy=-1;dy<=1;dy++)
       for(int32_t dx=-1;dx<=1;dx++)
       {
        int32_t yy=(int32_t)y+dy; if(yy<0) yy=0; if(yy>=(int32_t)H) yy=(int32_t)H-1;
        int32_t xx=(int32_t)x+dx; if(xx<0) xx=0; if(xx>=(int32_t)W) xx=(int32_t)W-1;
        acc+=real_image.GetElement(b,z,(uint32_t)yy,(uint32_t)xx);
       }
      double hp=val-acc/9.0;
      hs+=hp; hs2+=hp*hp;
      cnt++;
     }
   double m=s/cnt;
   double var=s2/cnt-m*m;
   double hm=hs/cnt;
   double ch_hf=(var>1e-12)?(hs2/cnt-hm*hm)/var:0.0;
   ch_hf_sum+=ch_hf;
   printf("real ch%u: mean=%+.4f var=%.4f std=%.4f HF=%.4f\n",z,m,var,std::sqrt(var),ch_hf);
  }
  printf(">>> USE IN SAMPLER v5:  HF_SIG = %.4f\n",ch_hf_sum/Z);
 }

 // ---- 1. Режим инференса + EMA-веса (как в сэмплере) ----
 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(true);
  DiffusionNet[layer]->SetInferenceMode(true);
 }

 CTensor<type_t> &eps_out=DiffusionNet[DiffusionNet.size()-1]->GetOutputTensor(); // ε_θ
 std::vector<type_t> eps_vec(TOTAL);   // сохранённый шум
 std::vector<type_t> x0p_vec(TOTAL);   // x̂0
 std::vector<type_t> err_vec(TOTAL);   // x̂0−x0
 std::mt19937 rng;                     // детерминированный шум (как в старом тесте)
 std::normal_distribution<type_t> gauss(0.0f,1.0f);

 printf(" t    HF_state | Var[e]  MAE     a-echo Var_h   pred_exc | x0err  HF_x0p HF_err\n");
 printf("-------------------------------------------------------------------------------\n");

 for(size_t ti=0;ti<t_list.size();ti++)
 {
  int32_t t=t_list[ti];
  if(t<1) t=1;
  if(t>TIME_COUNTER-1) t=TIME_COUNTER-1;

  type_t ab_t=sDiffusion.AlphaBar[t];
  type_t sqrt_ab=std::sqrt(std::max((type_t)1e-20f,ab_t));
  type_t sqrt_1m=std::sqrt(std::max((type_t)0.0f,(type_t)1.0f-ab_t));
  type_t x0_denom=std::max(sqrt_ab,sqrt_1m/X0_AMP_CAP);

  // ---- 2. x_t = √ᾱ·x0 + √(1−ᾱ)·ε; ε один и тот же для всех t (seed фиксирован) ----
  rng.seed(12345);
  size_t idx=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t z=0;z<Z;z++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++,idx++)
     {
      type_t e=gauss(rng);
      eps_vec[idx]=e;
      type_t x0=x0_vec[idx];
      x_t.SetElement(b,z,y,x,sqrt_ab*x0+sqrt_1m*e);
     }

  // HF forward-состояния — эталон для сэмплера
  double m_s,v_s,hf_state;
  StatsHFTensor(x_t,m_s,v_s,hf_state);

  // ---- 3. Прогон сети ----
  for(uint32_t b=0;b<BATCH_SIZE;b++)
   for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
    DiffusionNet[layer]->SetTimeStep(b,t);
  for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
   DiffusionNet[layer]->Forward();

  // ---- 4. Метрики: ε̂=a·ε+h, x̂0, ошибка ----
  double s_e=0,s_e2=0,s_ee=0,s_abs=0,s_err2=0;
  idx=0;
  for(uint32_t b=0;b<B;b++)
   for(uint32_t z=0;z<Z;z++)
    for(uint32_t y=0;y<H;y++)
     for(uint32_t x=0;x<W;x++,idx++)
     {
      type_t ep=eps_out.GetElement(b,z,y,x);                 // ε_θ сети
      type_t e=eps_vec[idx];                                 // истинный ε
      type_t xt=x_t.GetElement(b,z,y,x);                     // зашумлённый вход
      type_t x0p=(xt-sqrt_1m*ep)/x0_denom;                   // восстановление x0 (с cap, как в v5)
      if(!std::isfinite(x0p)) x0p=0;
      type_t delta=x0p-x0_vec[idx];

      x0p_vec[idx]=x0p;
      err_vec[idx]=delta;

      s_e+=ep; s_e2+=(double)ep*ep;
      s_ee+=(double)ep*e;
      s_abs+=std::fabs((double)(ep-e));
      s_err2+=(double)delta*delta;
     }
  double m_e=s_e/TOTAL;
  double vare=s_e2/TOTAL-m_e*m_e;
  double a_echo=s_ee/TOTAL;                                  // Var[ε]=1 ⇒ a = Cov(ε̂,ε)
  double varh=vare-a_echo*a_echo;
  if(varh<0) varh=0;
  double mae=s_abs/TOTAL;
  double x0err=std::sqrt(s_err2/TOTAL);
  double sched=1.0-(double)ab_t;
  double pred_excess=sched*varh/std::max(1e-9,1.0-sched*a_echo*a_echo);

  // ---- 5. HF ошибки и x̂0 ----
  double m1,v1,hf_err,m2,v2,hf_x0p;
  StatsHFVec(err_vec,m1,v1,hf_err);
  StatsHFVec(x0p_vec,m2,v2,hf_x0p);

  printf("%4d  %8.4f | %6.3f  %6.3f  %6.3f  %6.4f  %8.4f | %6.4f %6.4f %6.4f\n",
         t,hf_state,vare,mae,a_echo,varh,pred_excess,x0err,hf_x0p,hf_err);

  // ---- 6. Сохранение картинок: real | x0pred | err×3 (денормализованные) ----
  for(uint32_t b=0;b<SAVE_IMG_COUNT;b++)
  {
   char str[256];
   sprintf(str,"Test/X0/x0_t%03d_real_%u.tga",t,b);
   SaveDenormVec(x0_vec,str,b,1.0);
   sprintf(str,"Test/X0/x0_t%03d_pred_%u.tga",t,b);
   SaveDenormVec(x0p_vec,str,b,1.0);
   sprintf(str,"Test/X0/x0_t%03d_err3x_%u.tga",t,b);
   SaveDenormVec(err_vec,str,b,3.0);
  }
 }

 printf("-------------------------------------------------------------------------------\n");
 printf("HF_state(t) — эталон: сравнить с 'noise-budget t=...: HF=' из лога сэмплера v5\n");
 printf("pred_exc    — сравнить с (n2−sched) из v5 на тех же t\n");
 printf("HF_err ~0.85+ → ошибка-зерно (сэмплер); HF_err ~0.1-0.2 → ошибка-гладкость (retrain γ=20)\n");

 for(uint32_t layer=0;layer<DiffusionNet.size();layer++)
 {
  DiffusionNet[layer]->SetUseEMA(false);
  DiffusionNet[layer]->SetInferenceMode(false);
 }
}


//----------------------------------------------------------------------------------------------------
//вес min-SNR для шага диффузии: w=min(SNR,gamma)/SNR, SNR=ᾱ/(1-ᾱ)
//при SNR<gamma вес равен 1 (средние и большие t), при малых t вклад образца подавляется
//----------------------------------------------------------------------------------------------------
template<class type_t>
type_t CModelBasicDiffusion<type_t>::GetMinSNRWeight(uint32_t time_step,type_t gamma)
{
 double alfa_bar=static_cast<double>(sDiffusion.AlphaBar[time_step]);
 double delta_bar=1.0-alfa_bar;
 if (delta_bar<1e-9) delta_bar=1e-9;//защита от деления на ноль у границы расписания
 double snr=alfa_bar/delta_bar;
 if (snr<static_cast<double>(gamma)) return(static_cast<type_t>(1));
 return(static_cast<type_t>(gamma/snr));
}

//****************************************************************************************************
//открытые функции
//****************************************************************************************************

//----------------------------------------------------------------------------------------------------
//выполнить
//----------------------------------------------------------------------------------------------------

template<class type_t>
void CModelBasicDiffusion<type_t>::Execute(void)
{
 //зададим размер динамической памяти на стороне устройства (1М по-умолчанию)
 //cudaDeviceSetLimit(cudaLimitMallocHeapSize,1024*1024*512);
 TrainingNet(true);
}

#endif
