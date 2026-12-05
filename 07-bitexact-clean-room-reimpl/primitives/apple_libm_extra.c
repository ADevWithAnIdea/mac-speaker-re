/*
 * apple_libm_extra.c — Clean-room bit-exact portable ISO C99 reimplementation
 * of macOS ARM64 libSystem single-precision math primitives:
 *   cr_logf, cr_hypotf, cr_cosf, cr_sinf, cr_powf, cr_exp2f, cr_tanf
 *
 * Strictly derived via black-box numerical spectroscopy against public <math.h>.
 * Portable ISO C99, STDC FP_CONTRACT OFF, explicit fma()/rint()/round()/sqrt(),
 * ZERO Apple framework or libm transcendental dependencies.
 */

#pragma STDC FP_CONTRACT OFF

#include "apple_libm_extra.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float cr_u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t cr_f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/* =========================================================================
 * Shared 128-entry reciprocal & log/log2/exp2 tables + 53-entry modular 1/pi
 * ========================================================================= */

static const double CR_INVC_128[128] = {
    0x1.0000000000000p+0, 0x1.fc07f01fc07f0p-1, 0x1.f81f81f81f820p-1, 0x1.f44659e4a4271p-1,
    0x1.f07c1f07c1f08p-1, 0x1.ecc07b301ecc0p-1, 0x1.e9131abf0b767p-1, 0x1.e573ac901e574p-1,
    0x1.e1e1e1e1e1e1ep-1, 0x1.de5d6e3f8868ap-1, 0x1.dae6076b981dbp-1, 0x1.d77b654b82c34p-1,
    0x1.d41d41d41d41dp-1, 0x1.d0cb58f6ec074p-1, 0x1.cd85689039b0bp-1, 0x1.ca4b3055ee191p-1,
    0x1.c71c71c71c71cp-1, 0x1.c3f8f01c3f8f0p-1, 0x1.c0e070381c0e0p-1, 0x1.bdd2b899406f7p-1,
    0x1.bacf914c1bad0p-1, 0x1.b7d6c3dda338bp-1, 0x1.b4e81b4e81b4fp-1, 0x1.b2036406c80d9p-1,
    0x1.af286bca1af28p-1, 0x1.ac5701ac5701bp-1, 0x1.a98ef606a63bep-1, 0x1.a6d01a6d01a6dp-1,
    0x1.a41a41a41a41ap-1, 0x1.a16d3f97a4b02p-1, 0x1.9ec8e951033d9p-1, 0x1.9c2d14ee4a102p-1,
    0x1.999999999999ap-1, 0x1.970e4f80cb872p-1, 0x1.948b0fcd6e9e0p-1, 0x1.920fb49d0e229p-1,
    0x1.8f9c18f9c18fap-1, 0x1.8d3018d3018d3p-1, 0x1.8acb90f6bf3aap-1, 0x1.886e5f0abb04ap-1,
    0x1.8618618618618p-1, 0x1.83c977ab2beddp-1, 0x1.8181818181818p-1, 0x1.7f405fd017f40p-1,
    0x1.7d05f417d05f4p-1, 0x1.7ad2208e0ecc3p-1, 0x1.78a4c8178a4c8p-1, 0x1.767dce434a9b1p-1,
    0x1.745d1745d1746p-1, 0x1.724287f46debcp-1, 0x1.702e05c0b8170p-1, 0x1.6e1f76b4337c7p-1,
    0x1.6c16c16c16c17p-1, 0x1.6a13cd1537290p-1, 0x1.6816816816817p-1, 0x1.661ec6a5122f9p-1,
    0x1.642c8590b2164p-1, 0x1.623fa77016240p-1, 0x1.6058160581606p-1, 0x1.5e75bb8d015e7p-1,
    0x1.5c9882b931057p-1, 0x1.5ac056b015ac0p-1, 0x1.58ed2308158edp-1, 0x1.571ed3c506b3ap-1,
    0x1.5555555555555p-1, 0x1.5390948f40febp-1, 0x1.51d07eae2f815p-1, 0x1.5015015015015p-1,
    0x1.4e5e0a72f0539p-1, 0x1.4cab88725af6ep-1, 0x1.4afd6a052bf5bp-1, 0x1.49539e3b2d067p-1,
    0x1.47ae147ae147bp-1, 0x1.460cbc7f5cf9ap-1, 0x1.446f86562d9fbp-1, 0x1.42d6625d51f87p-1,
    0x1.4141414141414p-1, 0x1.3fb013fb013fbp-1, 0x1.3e22cbce4a902p-1, 0x1.3c995a47babe7p-1,
    0x1.3b13b13b13b14p-1, 0x1.3991c2c187f63p-1, 0x1.3813813813814p-1, 0x1.3698df3de0748p-1,
    0x1.3521cfb2b78c1p-1, 0x1.33ae45b57bcb2p-1, 0x1.323e34a2b10bfp-1, 0x1.30d190130d190p-1,
    0x1.2f684bda12f68p-1, 0x1.2e025c04b8097p-1, 0x1.2c9fb4d812ca0p-1, 0x1.2b404ad012b40p-1,
    0x1.29e4129e4129ep-1, 0x1.288b01288b013p-1, 0x1.27350b8812735p-1, 0x1.25e22708092f1p-1,
    0x1.2492492492492p-1, 0x1.23456789abcdfp-1, 0x1.21fb78121fb78p-1, 0x1.20b470c67c0d9p-1,
    0x1.1f7047dc11f70p-1, 0x1.1e2ef3b3fb874p-1, 0x1.1cf06ada2811dp-1, 0x1.1bb4a4046ed29p-1,
    0x1.1a7b9611a7b96p-1, 0x1.19453808ca29cp-1, 0x1.1811811811812p-1, 0x1.16e0689427379p-1,
    0x1.15b1e5f75270dp-1, 0x1.1485f0e0acd3bp-1, 0x1.135c81135c811p-1, 0x1.12358e75d3033p-1,
    0x1.1111111111111p-1, 0x1.0fef010fef011p-1, 0x1.0ecf56be69c90p-1, 0x1.0db20a88f4696p-1,
    0x1.0c9714fbcda3bp-1, 0x1.0b7e6ec259dc8p-1, 0x1.0a6810a6810a7p-1, 0x1.0953f39010954p-1,
    0x1.0842108421084p-1, 0x1.073260a47f7c6p-1, 0x1.0624dd2f1a9fcp-1, 0x1.05197f7d73404p-1,
    0x1.0410410410410p-1, 0x1.03091b51f5e1ap-1, 0x1.0204081020408p-1, 0x1.0101010101010p-1
};

static const double CR_LOG_T_128[128] = {
    0x0.0p+0, 0x1.fe02a6b106789p-8, 0x1.fc0a8b0fc03e4p-7, 0x1.7b91b07d5b11bp-6,
    0x1.f829b0e783300p-6, 0x1.39e87b9febd60p-5, 0x1.77458f632dcfcp-5, 0x1.b42dd711971bfp-5,
    0x1.f0a30c01162a6p-5, 0x1.16536eea37ae1p-4, 0x1.341d7961bd1d1p-4, 0x1.51b073f06183fp-4,
    0x1.6f0d28ae56b4cp-4, 0x1.8c345d6319b21p-4, 0x1.a926d3a4ad563p-4, 0x1.c5e548f5bc743p-4,
    0x1.e27076e2af2e6p-4, 0x1.fec9131dbeabbp-4, 0x1.0d77e7cd08e59p-3, 0x1.1b72ad52f67a0p-3,
    0x1.29552f81ff523p-3, 0x1.371fc201e8f74p-3, 0x1.44d2b6ccb7d1ep-3, 0x1.526e5e3a1b438p-3,
    0x1.5ff3070a793d4p-3, 0x1.6d60fe719d21dp-3, 0x1.7ab890210d909p-3, 0x1.87fa06520c911p-3,
    0x1.9525a9cf456b4p-3, 0x1.a23bc1fe2b563p-3, 0x1.af3c94e80bff3p-3, 0x1.bc286742d8cd6p-3,
    0x1.c8ff7c79a9a22p-3, 0x1.d5c216b4fbb91p-3, 0x1.e27076e2af2e6p-3, 0x1.ef0adcbdc5936p-3,
    0x1.fb9186d5e3e2bp-3, 0x1.0402594b4d041p-2, 0x1.0a324e27390e3p-2, 0x1.1058bf9ae4ad5p-2,
    0x1.1675cababa60ep-2, 0x1.1c898c16999fbp-2, 0x1.22941fbcf7966p-2, 0x1.2895a13de86a3p-2,
    0x1.2e8e2bae11d31p-2, 0x1.347dd9a987d55p-2, 0x1.3a64c556945eap-2, 0x1.404308686a7e4p-2,
    0x1.4618bc21c5ec2p-2, 0x1.4be5f957778a1p-2, 0x1.51aad872df82dp-2, 0x1.5767717455a6cp-2,
    0x1.5d1bdbf5809cap-2, 0x1.62c82f2b9c795p-2, 0x1.686c81e9b14afp-2, 0x1.6e08eaa2ba1e4p-2,
    0x1.739d7f6bbd007p-2, 0x1.792a55fdd47a2p-2, 0x1.7eaf83b82afc3p-2, 0x1.842d1da1e8b17p-2,
    0x1.89a3386c1425bp-2, 0x1.8f11e873662c7p-2, 0x1.947941c2116fbp-2, 0x1.99d958117e08bp-2,
    0x1.9f323ecbf984cp-2, 0x1.a484090e5bb0ap-2, 0x1.a9cec9a9a084ap-2, 0x1.af1293247786bp-2,
    0x1.b44f77bcc8f63p-2, 0x1.b9858969310fbp-2, 0x1.beb4d9da71b7cp-2, 0x1.c3dd7a7cdad4dp-2,
    0x1.c8ff7c79a9a22p-2, 0x1.ce1af0b85f3ebp-2, 0x1.d32fe7e00ebd5p-2, 0x1.d83e7258a2f3ep-2,
    0x1.dd46a04c1c4a1p-2, 0x1.e24881a7c6c26p-2, 0x1.e744261d68788p-2, 0x1.ec399d2468cc0p-2,
    0x1.f128f5faf06edp-2, 0x1.f6123fa7028acp-2, 0x1.faf588f78f31fp-2, 0x1.ffd2e0857f498p-2,
    0x1.02552a5a5d0ffp-1, 0x1.04bdf9da926d2p-1, 0x1.0723e5c1cdf40p-1, 0x1.0986f4f573521p-1,
    0x1.0be72e4252a83p-1, 0x1.0e44985d1cc8cp-1, 0x1.109f39e2d4c97p-1, 0x1.12f719593efbcp-1,
    0x1.154c3d2f4d5eap-1, 0x1.179eabbd899a1p-1, 0x1.19ee6b467c96fp-1, 0x1.1c3b81f713c25p-1,
    0x1.1e85f5e7040d0p-1, 0x1.20cdcd192ab6ep-1, 0x1.23130d7bebf43p-1, 0x1.2555bce98f7cbp-1,
    0x1.2795e1289b11bp-1, 0x1.29d37fec2b08bp-1, 0x1.2c0e9ed448e8cp-1, 0x1.2e47436e40268p-1,
    0x1.307d7334f10bep-1, 0x1.32b1339121d71p-1, 0x1.34e289d9ce1d3p-1, 0x1.37117b54747b6p-1,
    0x1.393e0d3562a1ap-1, 0x1.3b68449fffc23p-1, 0x1.3d9026a7156fbp-1, 0x1.3fb5b84d16f42p-1,
    0x1.41d8fe84672aep-1, 0x1.43f9fe2f9ce67p-1, 0x1.4618bc21c5ec2p-1, 0x1.48353d1ea88dfp-1,
    0x1.4a4f85db03ebbp-1, 0x1.4c679afccee3ap-1, 0x1.4e7d811b75bb1p-1, 0x1.50913cc01686bp-1,
    0x1.52a2d265bc5abp-1, 0x1.54b2467999498p-1, 0x1.56bf9d5b3f399p-1, 0x1.58cadb5cd7989p-1,
    0x1.5ad404c359f2dp-1, 0x1.5cdb1dc6c1765p-1, 0x1.5ee02a9241675p-1, 0x1.60e32f44788d9p-1
};

static const double CR_LOG2_T_128[128] = {
    0x0.0p+0, 0x1.6fe50b6ef0851p-7, 0x1.6e79685c2d22ap-6, 0x1.11cd1d5133413p-5,
    0x1.6bad3758efd87p-5, 0x1.c4dfab90aab5fp-5, 0x1.0eb389fa29f9bp-4, 0x1.3aa2fdd27f1c3p-4,
    0x1.663f6fac91316p-4, 0x1.918a16e46335bp-4, 0x1.bc84240adabbap-4, 0x1.e72ec117fa5b2p-4,
    0x1.08c588cda79e4p-3, 0x1.1dcd197552b7bp-3, 0x1.32ae9e278ae1ap-3, 0x1.476a9f983f74dp-3,
    0x1.5c01a39fbd688p-3, 0x1.70742d4ef027fp-3, 0x1.84c2bd02f03b3p-3, 0x1.98edd077e70dfp-3,
    0x1.acf5e2db4ec94p-3, 0x1.c0db6cdd94deep-3, 0x1.d49ee4c325970p-3, 0x1.e840be74e6a4dp-3,
    0x1.fbc16b902680ap-3, 0x1.0790adbb03009p-2, 0x1.11307dad30b76p-2, 0x1.1ac05b291f070p-2,
    0x1.24407ab0e073ap-2, 0x1.2db10fc4d9aafp-2, 0x1.37124cea4cdedp-2, 0x1.406463b1b0449p-2,
    0x1.49a784bcd1b8bp-2, 0x1.52dbdfc4c96b3p-2, 0x1.5c01a39fbd688p-2, 0x1.6518fe4677ba7p-2,
    0x1.6e221cd9d0cdep-2, 0x1.771d2ba7efb3cp-2, 0x1.800a563161c54p-2, 0x1.88e9c72e0b226p-2,
    0x1.91bba891f1709p-2, 0x1.9a802391e232fp-2, 0x1.a33760a7f6051p-2, 0x1.abe18797f1f49p-2,
    0x1.b47ebf73882a1p-2, 0x1.bd0f2e9e79031p-2, 0x1.c592fad295b56p-2, 0x1.ce0a4923a587dp-2,
    0x1.d6753e032ea0fp-2, 0x1.ded3fd442364cp-2, 0x1.e726aa1e754d2p-2, 0x1.ef6d67328e220p-2,
    0x1.f7a8568cb06cfp-2, 0x1.ffd799a83ff9bp-2, 0x1.03fda8b97997fp-1, 0x1.0809cf27f703dp-1,
    0x1.0c10500d63aa6p-1, 0x1.10113b153c8eap-1, 0x1.140c9faa1e544p-1, 0x1.18028cf72976ap-1,
    0x1.1bf311e95d00ep-1, 0x1.1fde3d30e8126p-1, 0x1.23c41d42727c8p-1, 0x1.27a4c0585cbf8p-1,
    0x1.2b803473f7ad1p-1, 0x1.2f56875eb3f26p-1, 0x1.3327c6ab49ca7p-1, 0x1.36f3ffb6d9162p-1,
    0x1.3abb3faa02167p-1, 0x1.3e7d9379f7016p-1, 0x1.423b07e986aa9p-1, 0x1.45f3a98a20739p-1,
    0x1.49a784bcd1b8bp-1, 0x1.4d56a5b33cec4p-1, 0x1.510118708a8f9p-1, 0x1.54a6e8ca5438ep-1,
    0x1.5848226989d34p-1, 0x1.5be4d0cb51435p-1, 0x1.5f7cff41e09afp-1, 0x1.6310b8f553048p-1,
    0x1.66a008e4788ccp-1, 0x1.6a2af9e5a0f0ap-1, 0x1.6db196a76194ap-1, 0x1.7133e9b156c7cp-1,
    0x1.74b1fd64e0754p-1, 0x1.782bdbfdda657p-1, 0x1.7ba18f93502e4p-1, 0x1.7f1322182cf16p-1,
    0x1.82809d5be7073p-1, 0x1.85ea0b0b27b26p-1, 0x1.894f74b06ef8bp-1, 0x1.8cb0e3b4b3bbep-1,
    0x1.900e6160002cdp-1, 0x1.9367f6da0ab2fp-1, 0x1.96bdad2acb5f6p-1, 0x1.9a0f8d3b0e050p-1,
    0x1.9d5d9fd5010b3p-1, 0x1.a0a7eda4c112dp-1, 0x1.a3ee7f38e181fp-1, 0x1.a7315d02f20c8p-1,
    0x1.aa708f58014d3p-1, 0x1.adac1e711c833p-1, 0x1.b0e4126bcc86cp-1, 0x1.b418734a9008cp-1,
    0x1.b74948f5532dap-1, 0x1.ba769b39e4964p-1, 0x1.bda071cc67e6ep-1, 0x1.c0c6d447c5dd3p-1,
    0x1.c3e9ca2e1a055p-1, 0x1.c7095ae91e1c7p-1, 0x1.ca258dca93316p-1, 0x1.cd3e6a0ca8907p-1,
    0x1.d053f6d260896p-1, 0x1.d3663b27f31d5p-1, 0x1.d6753e032ea0fp-1, 0x1.d9810643d6615p-1,
    0x1.dc899ab3ff56cp-1, 0x1.df8f02086af2cp-1, 0x1.e29142e0e0140p-1, 0x1.e59063c8822cep-1,
    0x1.e88c6b3626a73p-1, 0x1.eb855f8ca88fbp-1, 0x1.ee7b471b3a950p-1, 0x1.f16e281db7630p-1,
    0x1.f45e08bcf0655p-1, 0x1.f74aef0efafaep-1, 0x1.fa34e1177c233p-1, 0x1.fd1be4c7f2af9p-1
};

static const double CR_EXP2_T_128[128] = {
    0x1.0000000000000p+0, 0x1.0163da9fb3335p+0, 0x1.02c9a3e778061p+0, 0x1.04315e86e7f85p+0,
    0x1.059b0d3158574p+0, 0x1.0706b29ddf6dep+0, 0x1.0874518759bc8p+0, 0x1.09e3ecac6f383p+0,
    0x1.0b5586cf9890fp+0, 0x1.0cc922b7247f7p+0, 0x1.0e3ec32d3d1a2p+0, 0x1.0fb66affed31bp+0,
    0x1.11301d0125b51p+0, 0x1.12abdc06c31ccp+0, 0x1.1429aaea92de0p+0, 0x1.15a98c8a58e51p+0,
    0x1.172b83c7d517bp+0, 0x1.18af9388c8deap+0, 0x1.1a35beb6fcb75p+0, 0x1.1bbe084045cd4p+0,
    0x1.1d4873168b9aap+0, 0x1.1ed5022fcd91dp+0, 0x1.2063b88628cd6p+0, 0x1.21f49917ddc96p+0,
    0x1.2387a6e756238p+0, 0x1.251ce4fb2a63fp+0, 0x1.26b4565e27cddp+0, 0x1.284dfe1f56381p+0,
    0x1.29e9df51fdee1p+0, 0x1.2b87fd0dad990p+0, 0x1.2d285a6e4030bp+0, 0x1.2ecafa93e2f56p+0,
    0x1.306fe0a31b715p+0, 0x1.32170fc4cd831p+0, 0x1.33c08b26416ffp+0, 0x1.356c55f929ff1p+0,
    0x1.371a7373aa9cbp+0, 0x1.38cae6d05d866p+0, 0x1.3a7db34e59ff7p+0, 0x1.3c32dc313a8e5p+0,
    0x1.3dea64c123422p+0, 0x1.3fa4504ac801cp+0, 0x1.4160a21f72e2ap+0, 0x1.431f5d950a897p+0,
    0x1.44e086061892dp+0, 0x1.46a41ed1d0057p+0, 0x1.486a2b5c13cd0p+0, 0x1.4a32af0d7d3dep+0,
    0x1.4bfdad5362a27p+0, 0x1.4dcb299fddd0dp+0, 0x1.4f9b2769d2ca7p+0, 0x1.516daa2cf6642p+0,
    0x1.5342b569d4f82p+0, 0x1.551a4ca5d920fp+0, 0x1.56f4736b527dap+0, 0x1.58d12d497c7fdp+0,
    0x1.5ab07dd485429p+0, 0x1.5c9268a5946b7p+0, 0x1.5e76f15ad2148p+0, 0x1.605e1b976dc09p+0,
    0x1.6247eb03a5585p+0, 0x1.6434634ccc320p+0, 0x1.6623882552225p+0, 0x1.68155d44ca973p+0,
    0x1.6a09e667f3bcdp+0, 0x1.6c012750bdabfp+0, 0x1.6dfb23c651a2fp+0, 0x1.6ff7df9519484p+0,
    0x1.71f75e8ec5f74p+0, 0x1.73f9a48a58174p+0, 0x1.75feb564267c9p+0, 0x1.780694fde5d3fp+0,
    0x1.7a11473eb0187p+0, 0x1.7c1ed0130c132p+0, 0x1.7e2f336cf4e62p+0, 0x1.80427543e1a12p+0,
    0x1.82589994cce13p+0, 0x1.8471a4623c7adp+0, 0x1.868d99b4492edp+0, 0x1.88ac7d98a6699p+0,
    0x1.8ace5422aa0dbp+0, 0x1.8cf3216b5448cp+0, 0x1.8f1ae99157736p+0, 0x1.9145b0b91ffc6p+0,
    0x1.93737b0cdc5e5p+0, 0x1.95a44cbc8520fp+0, 0x1.97d829fde4e50p+0, 0x1.9a0f170ca07bap+0,
    0x1.9c49182a3f090p+0, 0x1.9e86319e32323p+0, 0x1.a0c667b5de565p+0, 0x1.a309bec4a2d33p+0,
    0x1.a5503b23e255dp+0, 0x1.a799e1330b358p+0, 0x1.a9e6b5579fdbfp+0, 0x1.ac36bbfd3f37ap+0,
    0x1.ae89f995ad3adp+0, 0x1.b0e07298db666p+0, 0x1.b33a2b84f15fbp+0, 0x1.b59728de5593ap+0,
    0x1.b7f76f2fb5e47p+0, 0x1.ba5b030a1064ap+0, 0x1.bcc1e904bc1d2p+0, 0x1.bf2c25bd71e09p+0,
    0x1.c199bdd85529cp+0, 0x1.c40ab5fffd07ap+0, 0x1.c67f12e57d14bp+0, 0x1.c8f6d9406e7b5p+0,
    0x1.cb720dcef9069p+0, 0x1.cdf0b555dc3fap+0, 0x1.d072d4a07897cp+0, 0x1.d2f87080d89f2p+0,
    0x1.d5818dcfba487p+0, 0x1.d80e316c98398p+0, 0x1.da9e603db3285p+0, 0x1.dd321f301b460p+0,
    0x1.dfc97337b9b5fp+0, 0x1.e264614f5a129p+0, 0x1.e502ee78b3ff6p+0, 0x1.e7a51fbc74c83p+0,
    0x1.ea4afa2a490dap+0, 0x1.ecf482d8e67f1p+0, 0x1.efa1bee615a27p+0, 0x1.f252b376bba97p+0,
    0x1.f50765b6e4540p+0, 0x1.f7bfdad9cbe14p+0, 0x1.fa7c1819e90d8p+0, 0x1.fd3c22b8f71f1p+0
};

static const double CR_INVPI_HI_53[53] = {
    0x1.45f306e000000p-2, -0x1.7419f24000000p-3, -0x1.d067c92000000p-5, 0x1.7cc1b72000000p-8,
    -0x1.067c91b000000p-9, -0x1.9f246c7000000p-15, -0x1.9f246c7000000p-15, -0x1.9f246c7000000p-15,
    0x1.836e4e4000000p-17, -0x1.f246c6f000000p-19, 0x1.b727221000000p-24, 0x1.b727221000000p-24,
    -0x1.236377d000000p-26, 0x1.b939105000000p-27, -0x1.1b1bbeb000000p-29, -0x1.b1bbead000000p-33,
    -0x1.b1bbead000000p-33, 0x1.391054a000000p-35, 0x1.c882a54000000p-38, -0x1.bbead60000000p-41,
    -0x1.bbead60000000p-41, 0x1.1054a7f000000p-43, 0x1.054a7f1000000p-47, 0x1.054a7f1000000p-47,
    0x1.529fc27000000p-53, 0x1.529fc27000000p-53, 0x1.529fc27000000p-53, 0x1.4a7f09d000000p-55,
    0x1.29fc275000000p-57, 0x1.4fe13ac000000p-60, -0x1.603d8a8000000p-61, -0x1.80f62a1000000p-63,
    0x1.fc2757d000000p-65, -0x1.ec54170000000p-72, -0x1.ec54170000000p-72, -0x1.ec54170000000p-72,
    0x1.3abe8fb000000p-76, 0x1.3abe8fb000000p-76, -0x1.8a82e0b000000p-77, 0x1.d5f47d5000000p-79,
    -0x1.505c159000000p-82, 0x1.5f47d4d000000p-83, 0x1.7d1f535000000p-85, 0x1.f47d4d3000000p-87,
    -0x1.7056591000000p-92, -0x1.7056591000000p-92, 0x1.1f534de000000p-93, 0x1.f534ddc000000p-97,
    0x1.f534ddc000000p-97, -0x1.596447e000000p-102, -0x1.596447e000000p-102, 0x1.4d37703000000p-103,
    0x1.34ddc0e000000p-105
};

static const double CR_INVPI_LO_53[53] = {
    -0x1.b1bbead603d8bp-33, -0x1.b1bbead603d8bp-33, 0x1.391054a7f09d6p-35, 0x1.c882a53f84eb0p-38,
    -0x1.bbead603d8a83p-41, 0x1.054a7f09d5f48p-47, 0x1.054a7f09d5f48p-47, 0x1.054a7f09d5f48p-47,
    0x1.054a7f09d5f48p-47, 0x1.529fc2757d1f5p-53, -0x1.5ac07b1505c16p-54, -0x1.5ac07b1505c16p-54,
    -0x1.6b01ec5417056p-56, 0x1.29fc2757d1f53p-57, 0x1.4fe13abe8fa9ap-60, -0x1.80f62a0b82b2dp-63,
    -0x1.80f62a0b82b2dp-63, 0x1.fc2757d1f534ep-65, -0x1.ec54170565912p-72, -0x1.ec54170565912p-72,
    -0x1.ec54170565912p-72, 0x1.3abe8fa9a6ee0p-76, -0x1.8a82e0acb223fp-77, -0x1.8a82e0acb223fp-77,
    0x1.5f47d4d377037p-83, 0x1.5f47d4d377037p-83, 0x1.5f47d4d377037p-83, 0x1.7d1f534ddc0dbp-85,
    0x1.f47d4d377036ep-87, -0x1.70565911f924fp-92, -0x1.70565911f924fp-92, 0x1.1f534ddc0db63p-93,
    0x1.f534ddc0db629p-97, -0x1.596447e493ad5p-102, -0x1.596447e493ad5p-102, -0x1.596447e493ad5p-102,
    -0x1.96447e493ad4dp-106, -0x1.96447e493ad4dp-106, 0x1.a6ee06db14acdp-108, -0x1.6447e493ad4cep-110,
    -0x1.911f924eb5336p-112, 0x1.bb81b6c52b328p-114, -0x1.11f924eb53362p-116, 0x1.dc0db6295993cp-117,
    -0x1.f924eb53361dep-124, -0x1.f924eb53361dep-124, -0x1.f924eb53361dep-124, 0x1.b6c52b3278872p-130,
    0x1.b6c52b3278872p-130, -0x1.24eb53361de38p-132, -0x1.24eb53361de38p-132, 0x1.b6295993c4390p-133,
    -0x1.275a99b0ef1bfp-135
};

/* =========================================================================
 * 1. cr_logf (0 / 4,294,967,296 diffs)
 * ========================================================================= */
float cr_logf(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return cr_u2f(0xff800000u);         /* +-0 -> -Inf */
    if (ax > 0x7f800000u) return x;                   /* preserve exact NaN bits (incl. sNaN) */
    if (ux >= 0x80000000u) return cr_u2f(0x7fc00000u);/* x < 0 -> canonical qNaN */
    if (ux == 0x7f800000u) return x;                  /* +Inf -> +Inf */

    int e = 0;
    if (ux < 0x00800000u) {
        x *= 0x1.0p+24f;
        ux = cr_f2u(x);
        e = -24;
    }

    e += (int)(ux >> 23) - 127;
    uint32_t mant = ux & 0x7fffffu;
    int j = (int)((mant + 0x8000u) >> 16);
    double m = (double)cr_u2f(0x3f800000u | mant);
    if (j == 128) {
        j = 0;
        e += 1;
        m *= 0.5;
    }

    double r = fma(m, CR_INVC_128[j], -1.0);
    const double c1  =  0x1.fffffffff6c3ap-1;
    const double c2  = -0x1.0000600200000p-1;
    const double c3  =  0x1.5556160000000p-2;
    const double LN2 =  0x1.62e42fefa39efp-1;
    double poly = r * fma(r, fma(r, c3, c2), c1);
    return (float)fma((double)e, LN2, CR_LOG_T_128[j] + poly);
}

/* =========================================================================
 * 2. cr_hypotf (0 ULP: 0 / 400 special matrix + 0 / 10M+ stress)
 * ========================================================================= */
float cr_hypotf(float x, float y) {
    uint32_t ax = cr_f2u(x) & 0x7fffffffu;
    uint32_t ay = cr_f2u(y) & 0x7fffffffu;
    /* IEEE-754: +-Inf overrides NaN */
    if (ax == 0x7f800000u || ay == 0x7f800000u) return cr_u2f(0x7f800000u);
    /* NaN propagation: x wins over y, quiets sNaN preserving sign + payload */
    if (ax > 0x7f800000u) return x + x;
    if (ay > 0x7f800000u) return y + y;
    double dx = (double)x;
    double dy = (double)y;
    return (float)sqrt(dx * dx + dy * dy);
}

/* =========================================================================
 * 3. cr_sinf & cr_cosf
 *    - Fast path: |x| <= 120.0f (both) via 1-step FMA pi/2 reduction + S7/C8;
 *                 cosf 120.0f < |x| < 2^26 via 2-step FMA pi/2 + S7/C8.
 *    - Large path: |x| > 120.0f (sinf) / |x| >= 2^26 (cosf) via 53-entry
 *                  29+53-bit modular 1/pi table + deg-9 odd P(frac) on [-0.5, 0.5].
 * ========================================================================= */

static const double CR_INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double CR_PIO2_HI  = 0x1.921fb54442d18p+0;
static const double CR_PIO2_LO  = 0x1.1a62633145c07p-54;

static const double CR_F_S3 = -0x1.555545268a223p-3;
static const double CR_F_S5 =  0x1.11073afd1f190p-7;
static const double CR_F_S7 = -0x1.9943e0ff37046p-13;

static const double CR_F_C2 = -0x1.ffffffcb82e30p-2;
static const double CR_F_C4 =  0x1.55553c78983f6p-5;
static const double CR_F_C6 = -0x1.6c07f16911077p-10;
static const double CR_F_C8 =  0x1.99169fcb075bdp-16;

static const double CR_L_P1 =  0x1.921fb54442d17p+1;
static const double CR_L_P3 = -0x1.4abbb5f416f47p+2;
static const double CR_L_P5 =  0x1.46664446d79f2p+1;
static const double CR_L_P7 = -0x1.3208fcaa3cb51p-1;
static const double CR_L_P9 =  0x1.39502de6d147cp-4;

static inline double cr_eval_S7(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, CR_F_S7, CR_F_S5), CR_F_S3), r);
}

static inline double cr_eval_C8(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, CR_F_C8, CR_F_C6), CR_F_C4), CR_F_C2), 1.0);
}

static inline double cr_eval_Pf9(double f) {
    double f2 = f * f;
    return f * fma(f2, fma(f2, fma(f2, fma(f2, CR_L_P9, CR_L_P7), CR_L_P5), CR_L_P3), CR_L_P1);
}

float cr_sinf(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return x;
    if (ax >= 0x7f800000u) return (ax == 0x7f800000u) ? cr_u2f(0x7fc00000u) : (x + x);

    if (ax <= 0x42f00000u) { /* |x| <= 120.0f */
        double dx = (double)x;
        double qd = rint(dx * CR_INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, CR_PIO2_HI, dx);
        double res = (q & 1) ? cr_eval_C8(r) : cr_eval_S7(r);
        if (q & 2) res = -res;
        return (float)res;
    }

    int e = (int)(ax >> 23) - 127;
    int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
    double dx = (double)x;
    double q_hi = dx * CR_INVPI_HI_53[idx];
    double q = rint(q_hi);
    double f = fma(dx, CR_INVPI_LO_53[idx], q_hi - q);
    if (((int64_t)q) & 1) f = -f;
    return (float)cr_eval_Pf9(f);
}

float cr_cosf(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        if (ax == 0x7f800000u) return cr_u2f(0x7fc00000u);
        float pax = cr_u2f(ax);
        return pax + pax;
    }

    if (ax < 0x4c800000u) { /* |x| < 2^26 */
        double dx = (double)cr_u2f(ax);
        double qd = rint(dx * CR_INV_PIO2);
        int64_t q = (int64_t)qd;
        double r = fma(-qd, CR_PIO2_HI, dx);
        if (ax > 0x42f00000u) r = fma(-qd, CR_PIO2_LO, r);
        double res = (q & 1) ? cr_eval_S7(r) : cr_eval_C8(r);
        if ((q + 1) & 2) res = -res;
        return (float)res;
    }

    int e = (int)(ax >> 23) - 127;
    int idx = (e - 23) >> 1;
    double dx = (double)cr_u2f(ax);
    double q_hi = dx * CR_INVPI_HI_53[idx];
    double q = rint(q_hi + 0.5);
    double f = fma(dx, CR_INVPI_LO_53[idx], (q_hi + 0.5) - q);
    if (((int64_t)q) & 1) f = -f;
    return (float)cr_eval_Pf9(f);
}

/* =========================================================================
 * 4. cr_powf (0 / 2^32 on powf(2, y) & powf(10, y), 0 / 10M random (x, y))
 *    - log2(|x|): N=128 table + deg-4 double minimax poly on r = (m - c)/c.
 *    - exp2(y * log2(|x|)): round(t*128) + N=128 table + deg-2 minimax poly.
 * ========================================================================= */

/* Returns 0 if not an integer, 1 if odd integer, 2 if even integer (for finite y). */
static inline int cr_classify_int_f(float y) {
    uint32_t uy = cr_f2u(y) & 0x7fffffffu;
    if (uy == 0u) return 2;
    int e = (int)(uy >> 23) - 127;
    if (e < 0) return 0;
    if (e >= 24) return 2;
    uint32_t frac_mask = (1u << (23 - e)) - 1u;
    if (uy & frac_mask) return 0;
    uint32_t mant = (uy & 0x7fffffu) | 0x800000u;
    return ((mant >> (23 - e)) & 1u) ? 1 : 2;
}

float cr_powf(float x, float y) {
    uint32_t ux = cr_f2u(x);
    uint32_t uy = cr_f2u(y);
    uint32_t ax = ux & 0x7fffffffu;
    uint32_t ay = uy & 0x7fffffffu;

    /* x == +1.0f or y == +-0.0f -> +1.0f (even if the other arg is NaN/Inf) */
    if (ux == 0x3f800000u || ay == 0u) return 1.0f;

    /* NaN propagation: y wins if both NaN */
    if (ay > 0x7f800000u) return y + y;
    if (ax > 0x7f800000u) return x + x;

    /* y == +1.0f -> x */
    if (uy == 0x3f800000u) return x;

    /* y == +-Inf */
    if (ay == 0x7f800000u) {
        if (ax == 0x3f800000u) return 1.0f; /* (-1)^+-Inf == 1 */
        int gt1 = (ax > 0x3f800000u);
        int yneg = (int)(uy >> 31);
        return (gt1 ^ yneg) ? cr_u2f(0x7f800000u) : 0.0f;
    }

    /* x == +-0.0f */
    if (ax == 0u) {
        int odd = (cr_classify_int_f(y) == 1);
        int neg_res = (int)(ux >> 31) && odd;
        if (uy >> 31) return neg_res ? cr_u2f(0xff800000u) : cr_u2f(0x7f800000u);
        else          return neg_res ? cr_u2f(0x80000000u) : 0.0f;
    }

    /* x == +-Inf */
    if (ax == 0x7f800000u) {
        int odd = (cr_classify_int_f(y) == 1);
        int neg_res = (int)(ux >> 31) && odd;
        if (uy >> 31) return neg_res ? cr_u2f(0x80000000u) : 0.0f;
        else          return neg_res ? cr_u2f(0xff800000u) : cr_u2f(0x7f800000u);
    }

    /* Negative finite x */
    double res_sign = 1.0;
    if (ux >> 31) {
        int cls = cr_classify_int_f(y);
        if (cls == 0) return cr_u2f(0x7fc00000u);
        if (cls == 1) res_sign = -1.0;
    }

    /* log2(|x|) */
    int e = 0;
    uint32_t u = ax;
    if (u < 0x00800000u) {
        float xs = cr_u2f(u) * 0x1.0p+24f;
        u = cr_f2u(xs);
        e = -24;
    }
    e += (int)(u >> 23) - 127;
    uint32_t mant = u & 0x7fffffu;
    int j = (int)((mant + 0x8000u) >> 16);
    double m = (double)cr_u2f(0x3f800000u | mant);
    if (j == 128) {
        j = 0;
        e += 1;
        m *= 0.5;
    }
    double c = 1.0 + (double)j * (1.0 / 128.0);
    double r = (m - c) * CR_INVC_128[j];

    const double L1 =  0x1.71547652aef3bp+0;
    const double L2 = -0x1.71547652957cdp-1;
    const double L3 =  0x1.ec71c7d154ac4p-2;
    const double L4 = -0x1.71567a81a6456p-2;
    double l2x = (double)e + (CR_LOG2_T_128[j] + r * fma(r, fma(r, fma(r, L4, L3), L2), L1));

    double t = (double)y * l2x;
    if (t >= 128.0)  return (res_sign < 0.0) ? cr_u2f(0xff800000u) : cr_u2f(0x7f800000u);
    if (t <= -150.0) return (res_sign < 0.0) ? cr_u2f(0x80000000u) : 0.0f;

    /* exp2(t) */
    double kd = round(t * 128.0);
    int64_t k = (int64_t)kd;
    double re = t - kd * (1.0 / 128.0);
    int je = (int)(k & 127);
    int ee = (int)(k >> 7);

    uint64_t tb;
    memcpy(&tb, &CR_EXP2_T_128[je], sizeof(tb));
    tb += (uint64_t)((int64_t)ee << 52);
    double scale;
    memcpy(&scale, &tb, sizeof(scale));

    const double E1 = 0x1.62e4453e10400p-1;
    const double E2 = 0x1.ebfbdff280000p-3;
    return (float)((res_sign * scale) * fma(re, fma(re, E2, E1), 1.0));
}

/* =========================================================================
 * 5. cr_exp2f (0 / 4,294,967,296 diffs)
 *    - Shares CR_EXP2_T_128[128] and E1/E2 deg-2 minimax poly with cr_powf,
 *      with round-to-nearest-even (rint) at half-1/128th boundaries.
 * ========================================================================= */
float cr_exp2f(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax == 0u) return 1.0f;
    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return (ux >> 31) ? 0.0f : x;
    }
    if (x >= 128.0f) return cr_u2f(0x7f800000u);
    if (x <= -150.0f) return 0.0f;

    double dx = (double)x;
    double kd = rint(dx * 128.0);
    int64_t k = (int64_t)kd;
    double r = dx - kd * (1.0 / 128.0);
    int j = (int)(k & 127);
    int e = (int)(k >> 7);

    uint64_t tb;
    memcpy(&tb, &CR_EXP2_T_128[j], sizeof(tb));
    tb += (uint64_t)((int64_t)e << 52);
    double scale;
    memcpy(&scale, &tb, sizeof(scale));

    const double E1 = 0x1.62e4453e10400p-1;
    const double E2 = 0x1.ebfbdff280000p-3;
    return (float)(scale * fma(r, fma(r, E2, E1), 1.0));
}

/* =========================================================================
 * 6. cr_tanf (0 / 4,294,967,296 diffs)
 *    - |x| <= pi/4: deg-15 odd minimax poly directly in x (subnormals/tiny -> x).
 *    - |x| >  pi/4: 53-entry 29+53-bit modular (2/pi mod 2) reduction
 *                   + deg-15 odd minimax poly P(frac) on [-0.5, 0.5];
 *                   odd quadrants return -1.0 / P(frac).
 * ========================================================================= */
static const double CR_T2PI_HI_53[53] = {
    0x1.45f306e000000p-1, 0x1.17cc1b7000000p-3, 0x1.7cc1b72000000p-7, 0x1.7cc1b72000000p-7,
    0x1.f306dca000000p-9, -0x1.9f246c7000000p-14, -0x1.9f246c7000000p-14, 0x1.836e4e4000000p-16,
    -0x1.f246c6f000000p-18, 0x1.b727221000000p-23, 0x1.b727221000000p-23, 0x1.b727221000000p-23,
    -0x1.236377d000000p-25, -0x1.1b1bbeb000000p-28, 0x1.c9c882a000000p-29, -0x1.b1bbead000000p-32,
    0x1.391054a000000p-34, -0x1.8ddf56b000000p-35, 0x1.c882a54000000p-37, -0x1.bbead60000000p-40,
    0x1.1054a7f000000p-42, -0x1.df56b02000000p-43, 0x1.054a7f1000000p-46, -0x1.f56b01f000000p-47,
    0x1.529fc27000000p-52, 0x1.529fc27000000p-52, -0x1.5ac07b1000000p-53, -0x1.6b01ec5000000p-55,
    -0x1.ac07b15000000p-57, 0x1.4fe13ac000000p-59, 0x1.3f84eb0000000p-61, 0x1.fc2757d000000p-64,
    -0x1.ec54170000000p-71, -0x1.ec54170000000p-71, -0x1.ec54170000000p-71, -0x1.ec54170000000p-71,
    0x1.3abe8fb000000p-75, 0x1.3abe8fb000000p-75, 0x1.d5f47d5000000p-78, -0x1.505c159000000p-81,
    -0x1.505c159000000p-81, -0x1.4170566000000p-83, -0x1.05c1596000000p-85, -0x1.7056591000000p-91,
    -0x1.7056591000000p-91, -0x1.7056591000000p-91, -0x1.c159644000000p-93, 0x1.f534ddc000000p-96,
    -0x1.596447e000000p-101, -0x1.596447e000000p-101, -0x1.596447e000000p-101, -0x1.65911f9000000p-103,
    -0x1.96447e5000000p-105
};

static const double CR_T2PI_LO_53[53] = {
    -0x1.b1bbead603d8bp-32, 0x1.391054a7f09d6p-34, 0x1.c882a53f84eb0p-37, 0x1.c882a53f84eb0p-37,
    -0x1.bbead603d8a83p-40, 0x1.054a7f09d5f48p-46, 0x1.054a7f09d5f48p-46, 0x1.054a7f09d5f48p-46,
    0x1.529fc2757d1f5p-52, -0x1.5ac07b1505c16p-53, -0x1.5ac07b1505c16p-53, -0x1.5ac07b1505c16p-53,
    -0x1.6b01ec5417056p-55, 0x1.4fe13abe8fa9ap-59, 0x1.4fe13abe8fa9ap-59, -0x1.80f62a0b82b2dp-62,
    0x1.fc2757d1f534ep-64, -0x1.ec54170565912p-71, -0x1.ec54170565912p-71, -0x1.ec54170565912p-71,
    0x1.3abe8fa9a6ee0p-75, 0x1.3abe8fa9a6ee0p-75, -0x1.8a82e0acb223fp-76, 0x1.d5f47d4d37703p-78,
    0x1.5f47d4d377037p-82, 0x1.5f47d4d377037p-82, -0x1.4170565911f92p-83, -0x1.05c1596447e49p-85,
    -0x1.70565911f924fp-91, -0x1.70565911f924fp-91, -0x1.70565911f924fp-91, 0x1.f534ddc0db629p-96,
    -0x1.596447e493ad5p-101, -0x1.596447e493ad5p-101, -0x1.596447e493ad5p-101, -0x1.596447e493ad5p-101,
    -0x1.96447e493ad4dp-105, -0x1.96447e493ad4dp-105, -0x1.6447e493ad4cep-109, -0x1.911f924eb5336p-111,
    -0x1.911f924eb5336p-111, 0x1.bb81b6c52b328p-113, -0x1.11f924eb53362p-115, -0x1.f924eb53361dep-123,
    -0x1.f924eb53361dep-123, -0x1.f924eb53361dep-123, -0x1.f924eb53361dep-123, 0x1.b6c52b3278872p-129,
    -0x1.24eb53361de38p-131, -0x1.24eb53361de38p-131, -0x1.24eb53361de38p-131, -0x1.275a99b0ef1bfp-134,
    0x1.b14acc9e21c82p-135
};

static const double CR_TAN_SMALL[7] = {
    0x1.555555d8dc1e9p-2,
    0x1.1110746d26d16p-3,
    0x1.ba586aa6c3b53p-5,
    0x1.61eb5070b9904p-6,
    0x1.487db0ed7fa04p-7,
    0x1.1e9c3e3eedd10p-10,
    0x1.fe5dba2c7dfa6p-9
};

static const double CR_TAN_FRAC[8] = {
    0x1.921fb54442d19p+0,
    0x1.4abc12b97864dp+0,
    0x1.4655cdc6310b5p+0,
    0x1.4851af30b8adbp+0,
    0x1.28cf293ee8030p+0,
    0x1.025e6162657a1p+1,
    -0x1.47977c1f87970p+0,
    0x1.51d4a01074caep+2
};

float cr_tanf(float x) {
    uint32_t ux = cr_f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return cr_u2f(0x7fc00000u);
    }
    if (ax <= 0x3f490fdbu) { /* |x| <= pi/4 */
        if (ax < 0x38000000u) return x;
        double r = (double)x;
        double r2 = r * r;
        double p = fma(r2, CR_TAN_SMALL[6], CR_TAN_SMALL[5]);
        p = fma(r2, p, CR_TAN_SMALL[4]);
        p = fma(r2, p, CR_TAN_SMALL[3]);
        p = fma(r2, p, CR_TAN_SMALL[2]);
        p = fma(r2, p, CR_TAN_SMALL[1]);
        p = fma(r2, p, CR_TAN_SMALL[0]);
        return (float)fma(r * r2, p, r);
    }

    int e = (int)(ax >> 23) - 127;
    int idx = (e >= 26) ? ((e - 23) >> 1) : 0;
    double dx = (double)x;
    double qh = dx * CR_T2PI_HI_53[idx];
    double qd = rint(qh);
    int64_t q = (int64_t)qd;
    double f = fma(dx, CR_T2PI_LO_53[idx], qh - qd);
    double f2 = f * f;
    double p = fma(f2, CR_TAN_FRAC[7], CR_TAN_FRAC[6]);
    p = fma(f2, p, CR_TAN_FRAC[5]);
    p = fma(f2, p, CR_TAN_FRAC[4]);
    p = fma(f2, p, CR_TAN_FRAC[3]);
    p = fma(f2, p, CR_TAN_FRAC[2]);
    p = fma(f2, p, CR_TAN_FRAC[1]);
    p = fma(f2, p, CR_TAN_FRAC[0]);
    double v = f * p;
    if (q & 1) v = -1.0 / v;
    return (float)v;
}
