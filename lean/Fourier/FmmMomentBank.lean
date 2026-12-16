import Fourier.FmmPackRun

/-!
# A complete signed moment bank, including every order and target

This is a single Boolean program. The powers are generated once per
point, then each order uses a fixed two-run merge. The wire and gate
bills account for retaining *all* intermediate Boolean data until
copy-out. There is no data-dependent loop or table oracle.
-/

namespace Fourier.Fmm.Shared
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k l : ℕ} {S : Strict a X Y} (p : Positions S h)
  (b : Band a.d)

def sweepEnd (a : Plan) (h l : ℕ) := Frame.resolveEnd (2*2^h)
  (headerWidth a+span a) (a.d+4) (span a) (Comparator.merge h id) l

def sweepCost (a : Plan) (h : ℕ) :=
  Frame.mergeBill h 0 (headerWidth a+span a) (a.d+4) (span a)

theorem sweep_le (a : Plan) (h l : ℕ) : sweepEnd a h l ≤ l + sweepCost a h := by
  refine (Frame.merged_space h l (headerWidth a+span a) (a.d+4) (span a)).trans ?_
  rw [sweepCost,Frame.mergeBill,Frame.mergeBill,zero_add,add_assoc]

abbrev Targets (a : Plan) (h : ℕ) := Fin (2^h) × Fin (span a)

variable (H : ℕ) (T : Ports (ℕ × Fields a) n k) (z : Fin (n+k))

def fromOld (le : k ≤ l) (P : Program n l) : Ports (ℕ × Fields a) n l :=
  ⟨P,lift le ∘ T.output⟩

def sweep (r : ℕ) (le : k ≤ l) (P : Program n l) :
    Ports (Targets a H) n (sweepEnd a H l) :=
  let f := assemble (fromOld T le P) (lift le z) H r
  let u := Frame.merged (tag a) (item a) H f (lift le z)
  ⟨u.tape,fun j => u.reg (dst j.1) j.2⟩

theorem sweep_keeps (r : ℕ) (le : k ≤ l) (P : Program n l) :
    Keeps P (sweep H T z r le P).tape :=
  Frame.resolve_keeps (tag a) (item a) (2*2^H) (Comparator.merge H id)
    (assemble (fromOld T le P) (lift le z) H r) (lift le z)

def sweeps : Arithmetic.Batch (Targets a H) n k where
  endAt := fun _ => sweepEnd a H
  ge := fun _ _ => Frame.resolve_ge _ _ _ _ _ _
  make := fun i _ le P => sweep H T z i le P
  keeps := fun i _ le P => sweep_keeps H T z i le P

def signed (a : Plan) (v : Bits (span a)) :=
  Signed.val (v ∘ Fin.cast (span_eq a).symm)

def Correct (r : ℕ) (v : Targets a h → Bool) : Prop :=
  ∀ i : Fin (2^h), signed a (fun j => v (i,j)) =
    Evaluator.moment S.x S.y a b (p.point i) r

theorem sweep_correct (x : Bits n) (hz : T.tape.values x z = false)
    (staged : ∀ i < 2^h, Staged p b i (fun j => T.bits x (i,j)))
    (r : ℕ) (hr : r < a.p+1) (le : k ≤ l) (P : Program n l) (keep : Keeps T.tape P) :
    Correct p b r ((sweep h T z r le P).bits x) := by
  intro i
  let U := fromOld T le P
  have h0 : U.tape.values x (lift le z) = false := (keep.use le x z).trans hz
  have eq : U.bits x = T.bits x := funext (fun j => keep.use le x (T.output j))
  have has : ∀ j < 2^h, Staged p b j (fun i => U.bits x (j,i)) := by rw [eq]; exact staged
  have good := assembled p b ⟨r,hr⟩ U (lift le z) x h0 has
  exact Pair.exact p b ⟨r,hr⟩ (span_eq a) _ _ _ (lift le z) x h0 good i

namespace Input
variable (I : Input a n k)

def rootZero (H : ℕ) := lift ((I.stages b).size_ge (2^H)) I.z

def job (H : ℕ) := sweeps H (I.prepared b H) (I.rootZero b H)

def bank (H : ℕ) := (I.job b H).compile (I.prepared b H).tape (I.rootZero b H) (degree a+1)

theorem bank_keeps (H : ℕ) : Keeps I.tape (I.bank b H).tape :=
  (I.prepared_keeps b H).trans (Batch.compile_keeps _ _ _ _) ((I.stages b).size_ge _)

def budget (a : Plan) (H : ℕ) :=
  2^H*(10*(a.d+3)+1 + a.p*((a.d+1)*(span a +5*(span a+(a.d+1)))+5*span a)) +
  (a.p+1)*sweepCost a H

theorem bank_size (H : ℕ) : (I.job b H).size (degree a+1) ≤ k + budget a H := by
  apply (Batch.size_le (I.job b H) (m := degree a+1) (c := sweepCost a H)
    (fun _ _ _ => sweep_le a H _)).trans
  rw [budget,←add_assoc,degree_eq]
  exact Nat.add_le_add_right (I.prepared_size b H) _

variable {p I} {x : Bits n} (E : Encodes p I x)
include E

theorem bank_correct (r : Fin (a.p+1)) (i : Fin (2^h)) :
    signed a (fun j => (I.bank b h).bits x (r,i,j)) =
      Evaluator.moment S.x S.y a b (p.point i) r := by
  have h0 : (I.prepared b h).tape.values x (I.rootZero b h) = false :=
    ((I.prepared_keeps b h).use _ x I.z).trans E.zero
  have eq := (I.job b h).compile_correct (I.prepared b h).tape (I.rootZero b h)
    (m := degree a+1) x (Correct p b)
    (fun j hj => sweep_correct p b _ _ x h0 (prepared_correct b E) j
      (by rw [degree_eq] at hj; exact hj))
    r.val (by rw [degree_eq]; exact r.isLt)
  exact eq i

end Input
end Fourier.Fmm.Shared
