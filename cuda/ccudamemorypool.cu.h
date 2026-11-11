#ifndef C_CUDA_MEMORY_POOL_CU_H
#define C_CUDA_MEMORY_POOL_CU_H

//****************************************************************************************************
//Класс пула памяти CUDA
//****************************************************************************************************

#include <stdio.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include "handle_error.cu.h"
#include "../system/system.h"

//****************************************************************************************************
//подключаемые библиотеки
//****************************************************************************************************

//****************************************************************************************************
//макроопределения
//****************************************************************************************************

//****************************************************************************************************
//константы
//****************************************************************************************************

//****************************************************************************************************
//глобальные переменные
//****************************************************************************************************

//****************************************************************************************************
//предварительные объявления
//****************************************************************************************************

//****************************************************************************************************
//Класс пула памяти CUDA
//****************************************************************************************************
template<class type_t>
class CCUDAMemoryPool
{
 //-дружественные функции-------------------------------------------------------------------------------
 public:
  //-перечисления---------------------------------------------------------------------------------------
  //-структуры------------------------------------------------------------------------------------------
  struct SBlock
  {
   size_t Offset;///<смещение от начала
   size_t Size;///<размер блока
   bool Free;///<свободен ли блок
   SBlock *sBlock_PrevPtr;///<указатель на предыдущий блок
   SBlock *sBlock_NextPtr;///<указатель на следующий блок
  };
  //-константы------------------------------------------------------------------------------------------
 private:
  //-переменные-----------------------------------------------------------------------------------------
  void *PoolBasePtr=nullptr;
  SBlock *sBlock_HeadPtr=nullptr;
 public:
  //-конструктор----------------------------------------------------------------------------------------
  CCUDAMemoryPool(void);
  //-конструктор копирования----------------------------------------------------------------------------
  CCUDAMemoryPool(const CCUDAMemoryPool<type_t> &cCUDAMemoryPool)=delete;
  //-операция присваивания------------------------------------------------------------------------------
  CCUDAMemoryPool<type_t>& operator=(const CCUDAMemoryPool<type_t> &cCUDAMemoryPool)=delete;
  //-деструктор-----------------------------------------------------------------------------------------
  ~CCUDAMemoryPool();
 public:
  //-открытые функции-----------------------------------------------------------------------------------
  static CCUDAMemoryPool<type_t>& GetInstance(void);///<получить объект
  void CreatePool(size_t total_size);///<создать пул
  void* Allocate(size_t size);///<выделить память
  void Deallocate(void *ptr);///<освободить память
 private:
  //-закрытые функции-----------------------------------------------------------------------------------
  void DeletePool(void);///<удалить пул
  void SplitBlock(SBlock *sBlock_Ptr,size_t requested);///<разделить блок
  void Coalense(SBlock *sBlock_Ptr);///<объединить блоки
  SBlock* FindBlockByOffset(size_t offset);///<найти блок по смещению
};
//****************************************************************************************************
//конструктор и деструктор класса
//****************************************************************************************************

//----------------------------------------------------------------------------------------------------
//конструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CCUDAMemoryPool<type_t>::CCUDAMemoryPool(void)
{
}

//----------------------------------------------------------------------------------------------------
//деструктор
//----------------------------------------------------------------------------------------------------
template<class type_t>
CCUDAMemoryPool<type_t>::~CCUDAMemoryPool()
{
 DeletePool();
}
//****************************************************************************************************
//закрытые функции
//****************************************************************************************************

//----------------------------------------------------------------------------------------------------
///!удалить пул
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CCUDAMemoryPool<type_t>::DeletePool(void)
{
 SBlock *sBlock_Ptr=sBlock_HeadPtr;
 while(sBlock_Ptr!=nullptr)
 {
  SBlock *sBlock_NextPtr=sBlock_Ptr->sBlock_NextPtr;
  delete(sBlock_Ptr);
  sBlock_Ptr=sBlock_NextPtr;
 }
 if (PoolBasePtr!=nullptr) HANDLE_ERROR(cudaFree(PoolBasePtr));
 PoolBasePtr=nullptr;
 sBlock_HeadPtr=nullptr;
}

//----------------------------------------------------------------------------------------------------
///!разделить блок
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CCUDAMemoryPool<type_t>::SplitBlock(SBlock *sBlock_Ptr,size_t requested)
{
 //создаём новый свободный блок
 SBlock *sBlock_NewPtr=new SBlock{sBlock_Ptr->Offset+requested,sBlock_Ptr->Size-requested,true,sBlock_Ptr,sBlock_Ptr->sBlock_NextPtr};
 if (sBlock_Ptr->sBlock_NextPtr!=nullptr) sBlock_Ptr->sBlock_NextPtr->sBlock_PrevPtr=sBlock_NewPtr;//ставим новый блок предшествующим в следующем после того, который разделяем
 sBlock_Ptr->sBlock_NextPtr=sBlock_NewPtr;//ставим в разделяемый блок следующим вновь созданный блок
 sBlock_Ptr->Size=requested;
}

//----------------------------------------------------------------------------------------------------
///!объединить блоки
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CCUDAMemoryPool<type_t>::Coalense(SBlock *sBlock_Ptr)
{
 //слияние с предыдущим
 if (sBlock_Ptr->sBlock_NextPtr!=nullptr)
 {
  if (sBlock_Ptr->sBlock_NextPtr->Free==true)
  {
   SBlock *sBlock_SelectedPtr=sBlock_Ptr->sBlock_NextPtr;
   sBlock_Ptr->Size+=sBlock_SelectedPtr->Size;
   sBlock_Ptr->sBlock_NextPtr=sBlock_SelectedPtr->sBlock_NextPtr;
   if (sBlock_SelectedPtr->sBlock_NextPtr!=nullptr) sBlock_SelectedPtr->sBlock_NextPtr->sBlock_PrevPtr=sBlock_Ptr;
   delete(sBlock_SelectedPtr);
  }
 }
 //слияние с последующим
 if (sBlock_Ptr->sBlock_PrevPtr!=nullptr)
 {
  if (sBlock_Ptr->sBlock_PrevPtr->Free==true)
  {
   SBlock *sBlock_SelectedPtr=sBlock_Ptr->sBlock_PrevPtr;
   sBlock_SelectedPtr->Size+=sBlock_Ptr->Size;
   sBlock_SelectedPtr->sBlock_NextPtr=sBlock_Ptr->sBlock_NextPtr;
   if (sBlock_Ptr->sBlock_NextPtr!=nullptr) sBlock_Ptr->sBlock_NextPtr->sBlock_PrevPtr=sBlock_SelectedPtr;
   delete(sBlock_Ptr);
  }
 }
}

//----------------------------------------------------------------------------------------------------
///!найти блок по смещению
//----------------------------------------------------------------------------------------------------
template<class type_t>
CCUDAMemoryPool<type_t>::SBlock* CCUDAMemoryPool<type_t>::FindBlockByOffset(size_t offset)
{
 SBlock *sBlock_Ptr=sBlock_HeadPtr;
 while(sBlock_Ptr!=nullptr)
 {
  if (sBlock_Ptr->Offset==offset) return(sBlock_Ptr);
  sBlock_Ptr=sBlock_Ptr->sBlock_NextPtr;
 }
 return(nullptr);
}


//****************************************************************************************************
//открытые функции класса
//****************************************************************************************************

//----------------------------------------------------------------------------------------------------
///!получить объект
//----------------------------------------------------------------------------------------------------
template<class type_t>
CCUDAMemoryPool<type_t>& CCUDAMemoryPool<type_t>::GetInstance(void)
{
 static CCUDAMemoryPool<type_t> cCUDAMemoryPool;
 return(cCUDAMemoryPool);
}

//----------------------------------------------------------------------------------------------------
///!создать пул
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CCUDAMemoryPool<type_t>::CreatePool(size_t total_size)
{
 DeletePool();
 HANDLE_ERROR(cudaMalloc(&PoolBasePtr,total_size));
 sBlock_HeadPtr=new SBlock{0,total_size,true,nullptr,nullptr};
}

//----------------------------------------------------------------------------------------------------
///!выделить память
//----------------------------------------------------------------------------------------------------
template<class type_t>
void* CCUDAMemoryPool<type_t>::Allocate(size_t size)
{
 if (size==0) return(nullptr);
 if (sBlock_HeadPtr==nullptr || PoolBasePtr==nullptr) throw("Пул памяти CUDA не создан!");
 SBlock *sBlock_Ptr=sBlock_HeadPtr;
 while(sBlock_Ptr!=nullptr)
 {
  if (sBlock_Ptr->Free==true && sBlock_Ptr->Size>=size)
  {
   if (sBlock_Ptr->Size>size) SplitBlock(sBlock_Ptr,size);//разрезаем блок
   sBlock_Ptr->Free=false;
   return(static_cast<uint8_t*>(PoolBasePtr)+sBlock_Ptr->Offset);
  }
  sBlock_Ptr=sBlock_Ptr->sBlock_NextPtr;
 }
 throw("Пул памяти CUDA исчерпан!\r\n");
 return(nullptr);//пул исчерпан
}

//----------------------------------------------------------------------------------------------------
///!освободить память
//----------------------------------------------------------------------------------------------------
template<class type_t>
void CCUDAMemoryPool<type_t>::Deallocate(void *ptr)
{
 if (ptr==nullptr) return;
 size_t offset=static_cast<uint8_t*>(ptr)-static_cast<uint8_t*>(PoolBasePtr);
 SBlock *sBlock_Ptr=FindBlockByOffset(offset);
 if (sBlock_Ptr==nullptr) return;
 if (sBlock_Ptr->Free==true) return;
 sBlock_Ptr->Free=true;
 Coalense(sBlock_Ptr);//выполняем слияние блоков, если возможно
}
#endif
