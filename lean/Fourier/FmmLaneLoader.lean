import Fourier.FmmLaneWords

/-!
# Layer-by-layer sparse sampler load and unload

The lanes may share a retained input of arbitrary type T. The LaneMap
specifies physical wire positions for the local register. The remaining
wires can hold arbitrary functions of T. A subset of the available
query slots can be used. Unused answers are never copied out.
-/

namespace Fourier.Fmm.Rect
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior

structure Route (n d g : ℕ) where
  addr : Word g n
  source : Word (d+1) n
  partner : Fin (d+1) ↪ Fin n
  enabled : Fin n
  noAddr : ∀ i j, addr i ≠ partner j
  noSource : ∀ i j, source i ≠ partner j
  noEnable : ∀ j, enabled ≠ partner j

variable {n m k h g d b c : ℕ} {T : Type*}

def Route.command (r : Route n d g) (x : Bits n) : Command d :=
  ⟨value (x ∘ r.addr),x ∘ r.source,x ∘ r.partner,x r.enabled⟩

theorem Route.stable (r : Route n d g) (D : Dictionary h d) (b : ℕ) (side : Bool)
    (j : Fin (d+1)) (x : Bits n) :
    (r.command (CliffordT.flip (r.partner j) x)).payload D b side j =
      (r.command x).payload D b side j := by
  apply Command.stable
  · exact congrArg value (funext fun i => flip_other (r.noAddr i j) _)
  · exact funext fun i => flip_other (r.noSource i j) _
  · exact flip_other (r.noEnable j) _
  · intro l ne; exact flip_other (r.partner.injective.ne ne) _

structure LaneMap (T : Type*) (n m k : ℕ) where
  encode : T × (Fin k → Bits n) ↪ Bits m
  slot : Fin k × Fin n ↪ Fin m
  read : ∀ t z i j, encode (t,z) (slot (i,j)) = z i j
  flipAt : ∀ t z i j, encode (t,Function.update z i (CliffordT.flip j (z i))) =
    CliffordT.flip (slot (i,j)) (encode (t,z))

def LaneMap.wire (E : LaneMap T n m k) (j : Fin n) : Fin k ↪ Fin m :=
  ⟨fun i => E.slot (i,j),fun _ _ e => (Prod.mk.inj (E.slot.injective e)).1⟩

structure Layer (m c k h d b g : ℕ) where
  bank : Bank m c h d b
  side : Bool
  addr : Fin (2^h) → Word g (m+c)
  request : Fin k ↪ Fin (2^h)
  enabled : Fin k → Fin (m+c)

namespace Layer
variable (A : Layer m c k h d b g) (E : LaneMap T n m k) (r : Route n d g)
  (D : T → Dictionary h d) (j : Fin (d+1))

structure Represents : Prop where
  zero : ∀ t z, A.bank.tape.values (E.encode (t,z)) A.bank.z = false
  one : ∀ t z, A.bank.tape.values (E.encode (t,z)) A.bank.one = true
  dictionary : ∀ t z, A.bank.dictionary (E.encode (t,z)) = D t
  lane : ∀ t z i, A.bank.record A.addr (E.encode (t,z)) (A.request i) (A.enabled i) =
    r.command (z i)

def loader : Loader m (Bank.twoCash g h d b c) k (b+b+1) where
  tape := (A.bank.second A.side A.addr j).tape
  payload i := A.bank.fields A.side A.addr j (A.request i) (A.enabled i)

def answer (t : T) (x : Bits n) := (r.command x).payload (D t) b A.side j

theorem price : (A.loader j).word.length ≤ 30*(c + 2*Bank.bill g h d b) + k*(b+b+1) := by
  apply (A.loader j).price.trans
  unfold Bank.twoCash Bank.oneCash
  omega

variable {A E r D} (V : A.Represents E r D)
include V

theorem Represents.locality (t : T) (z : Fin k → Bits n) (i : Fin k) :
    (A.loader j).answer (E.encode (t,z)) i = A.answer r D j t (z i) := by
  refine (A.bank.bit_eq A.side A.addr (E.encode (t,z)) j (A.request i) (A.enabled i)
    (V.zero t z) (V.one t z)).trans ?_
  rw [V.lane,V.dictionary]
  rfl

theorem Represents.equivariant (t : T) (z : Fin k → Bits n) (i : Fin k) :
    (A.loader j).loaded E.encode (t,Function.update z i (CliffordT.flip (r.partner j) (z i))) =
      CliffordT.flip (Loader.target (Bank.twoCash g h d b c) (b+b+1) (E.wire (r.partner j)) i)
        ((A.loader j).loaded E.encode (t,z)) :=
  (A.loader j).equivariant E.encode (r.partner j) (E.wire (r.partner j))
    (fun _ _ _ => E.flipAt _ _ _ _) (A.answer r D j) (V.locality j)
    (fun t x => r.stable (D t) _ _ j x) t z i

theorem Represents.payload (t : T) (z : Fin k → Bits n) (i : Fin k) (p : Fin (b+b+1)) :
    (A.loader j).loaded E.encode (t,z) (Loader.port m (Bank.twoCash g h d b c) k (b+b+1) i p) =
      A.answer r D j t (z i) p :=
  ((A.loader j).get E.encode (t,z) i p).trans (congrFun (V.locality j t z i) p)

end Layer
end Fourier.Fmm.Rect
