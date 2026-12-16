import Fourier.BooleanLoop
import Fourier.FmmMomentBank

/-!
# Physical moment precomputation on the full dyadic schedule

One set of input coordinates and charges supplies all four bands per
level. The band, order and target indices are public wire addresses.
The program also covers depth zero, where no band exists.
-/

namespace Fourier.Fmm.Shared
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

def order (d : ℕ) : Band d ≃ Fin (d*4) :=
  Equiv.trans (Equiv.prodCongr (Equiv.refl (Fin d))
    ((Equiv.prodCongr finTwoEquiv.symm finTwoEquiv.symm).trans finProdFinEquiv))
    finProdFinEquiv

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k l : ℕ} {S : Strict a X Y} (p : Positions S h)

namespace Input
variable (I : Input a n k) (H : ℕ)

def extend (le : k ≤ l) (P : Program n l) : Input a n l :=
  ⟨P,lift le I.z,lift le I.one,fun i => lift le ∘ I.coord i,fun i => lift le ∘ I.charge i⟩

def bandJob (j : ℕ) (le : k ≤ l) (P : Program n l) : Emission (ℕ × Targets a H) n l :=
  if hj : j < a.d*4 then
    let J := I.extend le P
    let b := (order a.d).symm ⟨j,hj⟩
    let e := ((J.stages b).size_ge (2^H)).trans ((J.job b H).size_ge (degree a+1))
    ⟨_,e,J.bank b H⟩
  else ⟨l,le_rfl,P,fun _ => lift le I.z⟩

theorem band_keeps (j : ℕ) (le : k ≤ l) (P : Program n l) :
    Keeps P (I.bandJob H j le P).ports.tape := by
  by_cases hj : j < a.d*4
  · rw [bandJob,dif_pos hj]
    exact (I.extend le P).bank_keeps _ _
  · rw [bandJob,dif_neg hj]
    exact keeps_refl _

theorem band_size (j : ℕ) (hj : j < a.d*4) (le : k ≤ l) (P : Program n l) :
    (I.bandJob H j le P).last ≤ l + budget a H := by
  rw [bandJob,dif_pos hj]
  exact (I.extend le P).bank_size _ _

def schedule : Arithmetic.Loop (ℕ × Targets a H) n k where
  make := fun i _ le P => I.bandJob H i le P
  keeps := fun i _ le P => I.band_keeps H i le P

def full := (I.schedule H).compile I.tape I.z (a.d*4)

theorem full_keeps : Keeps I.tape (I.full H).ports.tape :=
  Loop.compile_keeps _ _ _ _

theorem full_size : (I.full H).last ≤ k + a.d*4*budget a H :=
  Loop.compile_size _ _ _ (fun i hi => I.band_size H i hi)

def CorrectBand (j : ℕ) (v : ℕ × Targets a h → Bool) :=
  ∀ hj : j < a.d*4, ∀ r : Fin (a.p+1), ∀ i : Fin (2^h),
    signed a (fun t => v (r,i,t)) =
      Evaluator.moment S.x S.y a ((order a.d).symm ⟨j,hj⟩) (p.point i) r

variable {p I} {x : Bits n} (E : Encodes p I x)
include E

theorem extend_encodes (le : k ≤ l) (P : Program n l) (keep : Keeps I.tape P) :
    Encodes p (I.extend le P) x := by
  refine ⟨(keep.use le x _).trans E.zero,(keep.use le x _).trans E.one,
    fun i hi => (keep.read le x _).trans (E.coord i hi),?_⟩
  intro i hi
  change (read P (lift le ∘ I.charge i) x:ℤ) ≡ _ [ZMOD 2^span a]
  rw [keep.read]
  exact E.charge i hi

theorem band_correct (j : ℕ) (hj : j < a.d*4) (le : k ≤ l) (P : Program n l)
    (keep : Keeps I.tape P) : CorrectBand p j ((I.bandJob h j le P).ports.bits x) := by
  rw [bandJob,dif_pos hj]
  intro hj' r i
  exact bank_correct _ (extend_encodes E le P keep) r i

theorem full_correct (b : Band a.d) (r : Fin (a.p+1)) (i : Fin (2^h)) :
    signed a (fun j => (I.full h).ports.bits x (order a.d b,r,i,j)) =
      Evaluator.moment S.x S.y a b (p.point i) r := by
  let u := order a.d b
  have e := (I.schedule h).compile_correct I.tape I.z (m := a.d*4) x (CorrectBand p)
    (fun j hj => band_correct E j hj) u u.isLt u.isLt r i
  simpa only [u,Fin.eta,Equiv.symm_apply_apply] using e

end Input
end Fourier.Fmm.Shared
