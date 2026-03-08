/*#include <stdio.h>
#include <stdlib.h>

int main() {
    FILE *inputFile, *outputFile;
    char ch;
    inputFile = fopen("module.c3_8.m.0.cv1.conv.weight.txt", "r");
    if (inputFile == NULL) {
        perror("error1");
        return 1;
    }
    outputFile = fopen("0module.c3_8.m.0.cv1.conv.weight.txt", "w");
    if (outputFile == NULL) {
        fclose(inputFile);
        perror("error2");
        return 1;
    }
	int first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
    int count = 0;  // ����ͳ����ֵ������
    int inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
    while ((ch = fgetc(inputFile))!= EOF) {
        if (ch ==',' || ch == '\n') {
            if (!first) {
                fputc(' ', outputFile);
                count++;
            }
            continue;
        }
        fputc(ch, outputFile);
        first = 0;
    }
	printf("number：%d\n", count);


// //2
//     inputFile = fopen("module.c3_5.cv2.conv.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_14_C3_KERNEL_2.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);	

// //3   
//     inputFile = fopen("module.c3_5.cv3.conv.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_14_C3_KERNEL_3.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);

// //4  
//     inputFile = fopen("module.c3_5.m.0.cv1.conv.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_14_BTK_1_KERNEL_1.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);

// //5   
//     inputFile = fopen("module.c3_5.m.0.cv2.conv.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_14_BTK_1_KERNEL_2.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);\

// //6   
//     inputFile = fopen("module.c3_8.cv3.conv.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_24_C3_KERNEL_3.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);    

// //7   
//     inputFile = fopen("module.head_conv1.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_11_CONV2D_KERNEL.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);

// //8   
//     inputFile = fopen("module.head_conv2.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_15_CONV2D_KERNEL.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);

// //9   
//     inputFile = fopen("module.sppf.cv1.conv.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("YOLO_10_SPPF_KERNEL_1.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);   

// //10   
//     inputFile = fopen("x4.txt", "r");
//     if (inputFile == NULL) {
//         perror("error1");
//         return 1;
//     }
//     outputFile = fopen("x41.txt", "w");
//     if (outputFile == NULL) {
//         fclose(inputFile);
//         perror("error2");
//         return 1;
//     }
// 	first = 1;  // ���ڱ���Ƿ��ǵ�һ����ֵ�����ƶ��ŵ����
//     count = 0;  // ����ͳ����ֵ������
//     inNumber = 0;  // ���ڱ���Ƿ����ڶ�ȡһ����ֵ
//     while ((ch = fgetc(inputFile))!= EOF) {
//         if (ch ==' ' || ch == '\n') {
//             if (!first) {
//                 fputc(',', outputFile);
//                 count++;
//             }
//             continue;
//         }
//         fputc(ch, outputFile);
//         first = 0;
//     }
// 	printf("number：%d\n", count);

    fclose(inputFile);
    fclose(outputFile);
    return 0;


}*/
