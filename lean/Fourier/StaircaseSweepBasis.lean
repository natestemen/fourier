import Fourier.StaircaseSweepDeck

/-!
# Signed basis columns at a compressed crossing

The occupied set is the free part, padded at its *front*. The coefficient
includes both the transposition convention and the forced-mode shuffle.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep.Marks
open CliffordT Cauchy Exterior DiagramWindow FiniteExterior Antisym

variable {X Y : Type} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]

theorem monomial (M : Matrix Y X ℂ) (i : X) (j : Y) (s : ℂ)
    (h : ∀ y, M y i = if y = j then s else 0) :
    M.toEuclideanLin (EuclideanSpace.basisFun _ ℂ i) =
      s • EuclideanSpace.basisFun _ ℂ j := by
  ext y
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,EuclideanSpace.basisFun_apply,
    h,mul_ite]

theorem sign_basis (s : X → ℤˣ) (i : X) :
    (signs s).toEuclideanLin (EuclideanSpace.basisFun _ ℂ i) =
      ((s i : ℤ) : ℂ) • EuclideanSpace.basisFun _ ℂ i := by
  apply monomial
  intro j
  by_cases e : j = i <;> simp [signs,e]

variable {R S : YoungDiagram} (c : Compatible R S) {k h q : ℕ} {a : FiniteExterior.Plan}

theorem rank_basis (e : X ≃ Y) (u : X → Fin k → ℕ) (i : X) :
    (signedRank c e u).toEuclideanLin (EuclideanSpace.basisFun _ ℂ i) =
      prefixSign c (u i) • EuclideanSpace.basisFun _ ℂ (e i) := by
  apply monomial
  intro j
  simp [signedRank,eq_comm]

section
variable {α : Type} [LinearOrder α] [Fintype α]
  (fit : Boolean.Arithmetic.Transfer.wires a.height (Antisym.bits a) ≤ q)
  (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K)

def raw (P : Basis α k) : Bits q :=
  Source.pad fit (Antisym.start (labels a ca) a.height (Padding.insert (extent a hk) P))

theorem sector_basis (P : Basis α k) :
    Antisym.sector a fit ca hk (EuclideanSpace.basisFun _ ℂ P) =
      EuclideanSpace.basisFun _ ℂ (raw fit ca hk P) := by
  rw [Antisym.sector,monomial _ P (Padding.insert (extent a hk) P) 1 (fun _ => rfl),one_smul]
  change Source.embed fit (Code.encode _ _) = _
  rw [Code.basis,Source.embed_basis]
  rfl

theorem sector_smul (s : ℂ) (x : Space (Basis α k)) :
    Antisym.sector a fit ca hk (s • x) = s • Antisym.sector a fit ca hk x := by
  rw [Antisym.sector,map_smul,map_smul,Antisym.sector]

end

variable (v : Option (window c).Physical) (le : Fintype.card (window c).Forced ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)

def bitsIn (i : (window c).In h) : Bits (Deck.qubits a) :=
  Fin.append (raw (Deck.capacity a) (input_cap c w) hk
    ((window c).freeIn (windowNodes c) (windowWeights c) le i)) (Deck.record c w)

def bitsOut (i : (window c).Out h) : Bits (Deck.qubits a) :=
  Fin.append (raw (Deck.capacity a) w.size hk
    ((window c).freeOut (windowNodes c) le i)) (Deck.record c w)

def phaseIn (i : (window c).In h) : ℂ :=
  ((before c h v i : ℤ) : ℂ) * prefixSign c (inKeys c le i)

def phaseOut (i : (window c).Out h) : ℂ :=
  ((after c h v i : ℤ) : ℂ) * prefixSign c (outKeys c le i)

theorem column_in (i : (window c).In h) :
    physicalIn c v le w hk (EuclideanSpace.basisFun _ ℂ i) =
      phaseIn c v le i • Batch.ket (bitsIn c le w hk i) := by
  rw [physicalIn,load,DiagramWindow.entry,sign_basis,map_smul,sourceRank,rank_basis,
    sector_smul,sector_smul,sector_basis,map_smul,map_smul,smul_smul]
  rw [← Batch.ket,Control.basis]
  rfl

theorem column_out (i : (window c).Out h) :
    physicalOut c v le w hk (EuclideanSpace.basisFun _ ℂ i) =
      phaseOut c v le i • Batch.ket (bitsOut c le w hk i) := by
  rw [physicalOut,unload,DiagramWindow.exit,sign_basis,map_smul,targetRank,rank_basis,
    sector_smul,sector_smul,sector_basis,map_smul,map_smul,smul_smul]
  rw [← Batch.ket,Control.basis]
  rfl

theorem expand_in (x : Space ((window c).In h)) :
    physicalIn c v le w hk x =
      ∑ i, x i • phaseIn c v le i • Batch.ket (bitsIn c le w hk i) := by
  have linear : physicalIn c v le w hk x =
      ∑ i, x i • physicalIn c v le w hk (EuclideanSpace.basisFun _ ℂ i) := by
    conv => lhs; rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
    simp only [physicalIn,load,DiagramWindow.entry,Antisym.sector,map_sum,map_smul]
    rfl
  simp only [linear,column_in]

theorem expand_out (x : Space ((window c).Out h)) :
    physicalOut c v le w hk x =
      ∑ i, x i • phaseOut c v le i • Batch.ket (bitsOut c le w hk i) := by
  have linear : physicalOut c v le w hk x =
      ∑ i, x i • physicalOut c v le w hk (EuclideanSpace.basisFun _ ℂ i) := by
    conv => lhs; rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
    simp only [physicalOut,unload,DiagramWindow.exit,Antisym.sector,map_sum,map_smul]
    rfl
  simp only [linear,column_out]

end Fourier.Staircase.Sweep.Marks
